// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

public sealed unsafe partial class VulkanBackend : IKnowledgeDistillationBackend, ISparseDistillationTeacherGradientBackend
{
    bool IKnowledgeDistillationBackend.AccumulatesComponentsInForward => false;

    private static string? s_glslKdReduceLossStrided;
    private static string? s_glslKdFullFwdDense;
    private static string? s_glslKdFullFwdIndex;
    private static string? s_glslKdFullBwdDense;
    private static string? s_glslKdFullBwdIndex;
    private static string? s_glslKdSparseFwdDense;
    private static string? s_glslKdSparseFwdIndex;
    private static string? s_glslKdSparseBwdDense;
    private static string? s_glslKdSparseBwdIndex;
    private static string? s_glslKdTempSoftmaxTopK;
    private static string? s_glslKdSparseBwdTeacher;
    private static string? s_glslKdAccumulateComponents;

    internal static string GlslKdReduceLossStrided => s_glslKdReduceLossStrided ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float row_stats_buf[]; };
layout(std430, set = 0, binding = 1) buffer B1 { float loss_out_buf[]; };
layout(push_constant) uniform Params { uint rows; uint stride; uint slot; } p;
shared float sdata[256];
void main()
{
    if (p.rows == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    float localSum = 0.0;
    for (uint r = tid; r < p.rows; r += 256u)
    {
        localSum += row_stats_buf[r * p.stride + p.slot];
    }
    sdata[tid] = localSum;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] += sdata[tid + st];
        memoryBarrierShared();
        barrier();
    }
    if (tid == 0u)
    {
        loss_out_buf[0] = sdata[0] / float(p.rows);
    }
}
"u8);

    internal static string GlslKdAccumulateComponents => s_glslKdAccumulateComponents ??= "#version 450\n" + DistillationLossComponents.CKernelDefines + GeneratedKernelUtf8.Decode(@"
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float row_stats_buf[]; };
layout(std430, set = 0, binding = 1) buffer B1 { float acc_buf[]; };
layout(push_constant) uniform Params { uint rows; uint compOffset; } p;
shared float sdata[256];
shared uint counts[256];
void main()
{
    uint tid = gl_LocalInvocationID.x;
    for (uint slot = 0u; slot < KD_COUNT; ++slot)
    {
        bool isCount = slot == KD_ROWS || slot == KD_LABELED_ROWS;
        uint count = 0u;
        float localSum = 0.0;
        for (uint r = tid; r < p.rows; r += 256u)
        {
            float value = row_stats_buf[p.compOffset + r * KD_COUNT + slot];
            if (isCount) count += uint(value); else localSum += value;
        }
        sdata[tid] = localSum;
        counts[tid] = count;
        memoryBarrierShared();
        barrier();
        for (uint st = 128u; st > 0u; st >>= 1u)
        {
            if (tid < st) {
                if (isCount) counts[tid] += counts[tid + st]; else sdata[tid] += sdata[tid + st];
            }
            memoryBarrierShared();
            barrier();
        }
        if (tid == 0u) {
            if (isCount) {
                uint n = counts[0];
                acc_buf[slot] = n > KD_MAX_EXACT_COUNT || acc_buf[slot] > float(KD_MAX_EXACT_COUNT - n)
                    ? uintBitsToFloat(0x7fc00000u) : acc_buf[slot] + float(n);
            } else acc_buf[slot] += sdata[0];
        }
        memoryBarrierShared();
        barrier();
    }
}
"u8);

    internal static string GlslKdFullFwdDense => s_glslKdFullFwdDense ??= "#version 450\n" + DistillationLossComponents.CKernelDefines + GeneratedKernelUtf8.Decode(@"
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float student_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float teacher_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { float dense_targets_buf[]; };
layout(std430, set = 0, binding = 3) buffer B3 { float row_stats_buf[]; };
layout(push_constant) uniform Params
{
    uint rows;
    uint cols;
    uint invTempBits;
    uint tempSqBits;
    uint alphaBits;
    uint softWeightBits;
    uint hasLabels;
    uint compOffset;
} p;
shared float sdata[256];
bool aidn_kd_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
bool aidn_kd_nonfinite(float v)
{
    return (floatBitsToUint(v) & 0x7f800000u) == 0x7f800000u;
}
float aidn_kd_max(float a, float b)
{
    if (aidn_kd_isnan(a)) return a;
    if (aidn_kd_isnan(b)) return b;
    return (b > a) ? b : a;
}
float aidn_kd_reduce_sum(float val, uint tid)
{
    sdata[tid] = val;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] += sdata[tid + st];
        memoryBarrierShared();
        barrier();
    }
    float res = sdata[0];
    memoryBarrierShared();
    barrier();
    return res;
}
float aidn_kd_reduce_max(float val, uint tid)
{
    sdata[tid] = val;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + st]);
        memoryBarrierShared();
        barrier();
    }
    float res = sdata[0];
    memoryBarrierShared();
    barrier();
    return res;
}
void main()
{
    if (p.rows == 0u || p.cols == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    float negInf = uintBitsToFloat(0xff800000u);
    float qnan = uintBitsToFloat(0x7fc00000u);
    float invTemp = uintBitsToFloat(p.invTempBits);
    float tempSq = uintBitsToFloat(p.tempSqBits);
    float alphaVal = uintBitsToFloat(p.alphaBits);
    float softWeight = uintBitsToFloat(p.softWeightBits);

    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        uint baseIdx = row * p.cols;
        uint st = row * 6u;
        float lmaxS = negInf;
        float lmaxT = negInf;
        for (uint c = tid; c < p.cols; c += 256u)
        {
            lmaxS = aidn_kd_max(lmaxS, student_buf[baseIdx + c]);
            lmaxT = aidn_kd_max(lmaxT, teacher_buf[baseIdx + c]);
        }
        float maxS = aidn_kd_reduce_max(lmaxS, tid);
        float maxT = aidn_kd_reduce_max(lmaxT, tid);

        if (aidn_kd_nonfinite(maxS) || aidn_kd_nonfinite(maxT))
        {
            if (tid == 0u)
            {
                for (uint sIdx = 0u; sIdx < 6u; ++sIdx) row_stats_buf[st + sIdx] = qnan;
                if (p.compOffset > 0u)
                {
                    uint cb = p.compOffset + row * KD_COUNT;
                    for (uint cIdx = 0u; cIdx < KD_ROWS; ++cIdx) row_stats_buf[cb + cIdx] = qnan;
                    row_stats_buf[cb + KD_HARD_CE] = (p.hasLabels != 0u) ? qnan : 0.0;
                    row_stats_buf[cb + KD_ROWS] = 1.0;
                    row_stats_buf[cb + KD_LABELED_ROWS] = (p.hasLabels != 0u) ? 1.0 : 0.0;
                }
            }
            memoryBarrierShared();
            barrier();
            continue;
        }

        float lsumST = 0.0;
        float lsumTT = 0.0;
        float lsumS1 = 0.0;
        for (uint c = tid; c < p.cols; c += 256u)
        {
            float zs = student_buf[baseIdx + c];
            lsumST += exp((zs - maxS) * invTemp);
            lsumTT += exp((teacher_buf[baseIdx + c] - maxT) * invTemp);
            if (p.hasLabels != 0u) lsumS1 += exp(zs - maxS);
        }
        float logSumST = log(aidn_kd_reduce_sum(lsumST, tid));
        float logSumTT = log(aidn_kd_reduce_sum(lsumTT, tid));
        float logSumS1 = (p.hasLabels != 0u) ? log(aidn_kd_reduce_sum(lsumS1, tid)) : 0.0;

        float lkl = 0.0;
        float lent = 0.0;
        float lagree = 0.0;
        float lhard = 0.0;
        for (uint c = tid; c < p.cols; c += 256u)
        {
            float zs = student_buf[baseIdx + c];
            float u = (teacher_buf[baseIdx + c] - maxT) * invTemp - logSumTT;
            float pT = exp(u);
            if (p.compOffset > 0u)
            {
                if (pT > 0.0) lent -= pT * u;
                if (student_buf[baseIdx + c] == maxS && teacher_buf[baseIdx + c] == maxT) lagree = 1.0;
            }
            if (pT > 0.0)
            {
                float v = (zs - maxS) * invTemp - logSumST;
                lkl += pT * (u - v);
            }
            if (p.hasLabels != 0u)
            {
                float tv = dense_targets_buf[baseIdx + c];
                if (aidn_kd_isnan(tv) || tv > 0.0 || tv < 0.0)
                {
                    lhard -= tv * ((zs - maxS) - logSumS1);
                }
            }
        }
        float klRow = aidn_kd_reduce_sum(lkl, tid);
        float entRow = 0.0;
        float agreeRow = 0.0;
        if (p.compOffset > 0u)
        {
            entRow = aidn_kd_reduce_sum(lent, tid);
            agreeRow = aidn_kd_reduce_max(lagree, tid);
        }
        float hardRow = (p.hasLabels != 0u) ? aidn_kd_reduce_sum(lhard, tid) : 0.0;
        if (tid == 0u)
        {
            row_stats_buf[st] = maxS;
            row_stats_buf[st + 1u] = logSumST;
            row_stats_buf[st + 2u] = maxT;
            row_stats_buf[st + 3u] = logSumTT;
            row_stats_buf[st + 4u] = logSumS1;
            row_stats_buf[st + 5u] = softWeight * (klRow * tempSq) + alphaVal * hardRow;
            if (p.compOffset > 0u)
            {
                uint cb = p.compOffset + row * KD_COUNT;
                row_stats_buf[cb + KD_SOFT_KL] = klRow * tempSq;
                row_stats_buf[cb + KD_HARD_CE] = (p.hasLabels != 0u) ? hardRow : 0.0;
                row_stats_buf[cb + KD_ENTROPY] = entRow;
                row_stats_buf[cb + KD_AGREEMENT] = agreeRow;
                row_stats_buf[cb + KD_ROWS] = 1.0;
                row_stats_buf[cb + KD_LABELED_ROWS] = (p.hasLabels != 0u) ? 1.0 : 0.0;
            }
        }
        memoryBarrierShared();
        barrier();
    }
}
"u8);

    internal static string GlslKdFullFwdIndex => s_glslKdFullFwdIndex ??= "#version 450\n" + DistillationLossComponents.CKernelDefines + GeneratedKernelUtf8.Decode(@"
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float student_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float teacher_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { int target_idx_buf[]; };
layout(std430, set = 0, binding = 3) buffer B3 { float row_stats_buf[]; };
layout(push_constant) uniform Params
{
    uint rows;
    uint cols;
    uint invTempBits;
    uint tempSqBits;
    uint alphaBits;
    uint softWeightBits;
    uint compOffset;
} p;
shared float sdata[256];
bool aidn_kd_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
bool aidn_kd_nonfinite(float v)
{
    return (floatBitsToUint(v) & 0x7f800000u) == 0x7f800000u;
}
float aidn_kd_max(float a, float b)
{
    if (aidn_kd_isnan(a)) return a;
    if (aidn_kd_isnan(b)) return b;
    return (b > a) ? b : a;
}
float aidn_kd_reduce_sum(float val, uint tid)
{
    sdata[tid] = val;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] += sdata[tid + st];
        memoryBarrierShared();
        barrier();
    }
    float res = sdata[0];
    memoryBarrierShared();
    barrier();
    return res;
}
float aidn_kd_reduce_max(float val, uint tid)
{
    sdata[tid] = val;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + st]);
        memoryBarrierShared();
        barrier();
    }
    float res = sdata[0];
    memoryBarrierShared();
    barrier();
    return res;
}
void main()
{
    if (p.rows == 0u || p.cols == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    float negInf = uintBitsToFloat(0xff800000u);
    float qnan = uintBitsToFloat(0x7fc00000u);
    float invTemp = uintBitsToFloat(p.invTempBits);
    float tempSq = uintBitsToFloat(p.tempSqBits);
    float alphaVal = uintBitsToFloat(p.alphaBits);
    float softWeight = uintBitsToFloat(p.softWeightBits);

    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        uint baseIdx = row * p.cols;
        uint st = row * 6u;
        float lmaxS = negInf;
        float lmaxT = negInf;
        for (uint c = tid; c < p.cols; c += 256u)
        {
            lmaxS = aidn_kd_max(lmaxS, student_buf[baseIdx + c]);
            lmaxT = aidn_kd_max(lmaxT, teacher_buf[baseIdx + c]);
        }
        float maxS = aidn_kd_reduce_max(lmaxS, tid);
        float maxT = aidn_kd_reduce_max(lmaxT, tid);

        if (aidn_kd_nonfinite(maxS) || aidn_kd_nonfinite(maxT))
        {
            if (tid == 0u)
            {
                for (uint sIdx = 0u; sIdx < 6u; ++sIdx) row_stats_buf[st + sIdx] = qnan;
                if (p.compOffset > 0u)
                {
                    uint cb = p.compOffset + row * KD_COUNT;
                    for (uint cIdx = 0u; cIdx < KD_ROWS; ++cIdx) row_stats_buf[cb + cIdx] = qnan;
                    row_stats_buf[cb + KD_HARD_CE] = (uint(target_idx_buf[row]) < p.cols) ? qnan : 0.0;
                    row_stats_buf[cb + KD_ROWS] = 1.0;
                    row_stats_buf[cb + KD_LABELED_ROWS] = (uint(target_idx_buf[row]) < p.cols) ? 1.0 : 0.0;
                }
            }
            memoryBarrierShared();
            barrier();
            continue;
        }

        float lsumST = 0.0;
        float lsumTT = 0.0;
        float lsumS1 = 0.0;
        for (uint c = tid; c < p.cols; c += 256u)
        {
            float zs = student_buf[baseIdx + c];
            lsumST += exp((zs - maxS) * invTemp);
            lsumTT += exp((teacher_buf[baseIdx + c] - maxT) * invTemp);
            lsumS1 += exp(zs - maxS);
        }
        float logSumST = log(aidn_kd_reduce_sum(lsumST, tid));
        float logSumTT = log(aidn_kd_reduce_sum(lsumTT, tid));
        float logSumS1 = log(aidn_kd_reduce_sum(lsumS1, tid));

        float lkl = 0.0;
        float lent = 0.0;
        float lagree = 0.0;
        for (uint c = tid; c < p.cols; c += 256u)
        {
            float u = (teacher_buf[baseIdx + c] - maxT) * invTemp - logSumTT;
            float pT = exp(u);
            if (p.compOffset > 0u)
            {
                if (pT > 0.0) lent -= pT * u;
                if (student_buf[baseIdx + c] == maxS && teacher_buf[baseIdx + c] == maxT) lagree = 1.0;
            }
            if (pT > 0.0)
            {
                float v = (student_buf[baseIdx + c] - maxS) * invTemp - logSumST;
                lkl += pT * (u - v);
            }
        }
        float klRow = aidn_kd_reduce_sum(lkl, tid);
        float entRow = 0.0;
        float agreeRow = 0.0;
        if (p.compOffset > 0u)
        {
            entRow = aidn_kd_reduce_sum(lent, tid);
            agreeRow = aidn_kd_reduce_max(lagree, tid);
        }
        if (tid == 0u)
        {
            int y = target_idx_buf[row];
            float hardRow = (y >= 0 && uint(y) < p.cols)
                ? -((student_buf[baseIdx + uint(y)] - maxS) - logSumS1)
                : 0.0;
            row_stats_buf[st] = maxS;
            row_stats_buf[st + 1u] = logSumST;
            row_stats_buf[st + 2u] = maxT;
            row_stats_buf[st + 3u] = logSumTT;
            row_stats_buf[st + 4u] = logSumS1;
            row_stats_buf[st + 5u] = softWeight * (klRow * tempSq) + alphaVal * hardRow;
            if (p.compOffset > 0u)
            {
                uint cb = p.compOffset + row * KD_COUNT;
                row_stats_buf[cb + KD_SOFT_KL] = klRow * tempSq;
                row_stats_buf[cb + KD_HARD_CE] = hardRow;
                row_stats_buf[cb + KD_ENTROPY] = entRow;
                row_stats_buf[cb + KD_AGREEMENT] = agreeRow;
                row_stats_buf[cb + KD_ROWS] = 1.0;
                row_stats_buf[cb + KD_LABELED_ROWS] = (uint(target_idx_buf[row]) < p.cols) ? 1.0 : 0.0;
            }
        }
        memoryBarrierShared();
        barrier();
    }
}
"u8);

    internal static string GlslKdFullBwdDense => s_glslKdFullBwdDense ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float student_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float teacher_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { float dense_targets_buf[]; };
layout(std430, set = 0, binding = 3) readonly buffer B3 { float row_stats_buf[]; };
layout(std430, set = 0, binding = 4) readonly buffer B4 { float grad_out_buf[]; };
layout(std430, set = 0, binding = 5) buffer B5 { float grad_student_buf[]; };
layout(push_constant) uniform Params
{
    uint rows;
    uint cols;
    uint tempBits;
    uint invTempBits;
    uint alphaBits;
    uint softWeightBits;
    uint hasLabels;
    uint addFlag;
} p;
shared float sdata[256];
bool aidn_kd_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
float aidn_kd_reduce_sum(float val, uint tid)
{
    sdata[tid] = val;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] += sdata[tid + st];
        memoryBarrierShared();
        barrier();
    }
    float res = sdata[0];
    memoryBarrierShared();
    barrier();
    return res;
}
void main()
{
    if (p.rows == 0u || p.cols == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    float temp = uintBitsToFloat(p.tempBits);
    float invTemp = uintBitsToFloat(p.invTempBits);
    float alphaVal = uintBitsToFloat(p.alphaBits);
    float softWeight = uintBitsToFloat(p.softWeightBits);
    float upstream = grad_out_buf[0] / float(p.rows);
    float softScale = upstream * softWeight * temp;
    float hardScale = upstream * alphaVal;
    float qnan = uintBitsToFloat(0x7fc00000u);

    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        uint baseIdx = row * p.cols;
        uint st = row * 6u;
        float maxS = row_stats_buf[st];
        float logSumST = row_stats_buf[st + 1u];
        float maxT = row_stats_buf[st + 2u];
        float logSumTT = row_stats_buf[st + 3u];
        float logSumS1 = row_stats_buf[st + 4u];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(maxT) || aidn_kd_isnan(upstream))
        {
            for (uint c = tid; c < p.cols; c += 256u)
            {
                grad_student_buf[baseIdx + c] = qnan;
            }
            memoryBarrierShared();
            barrier();
            continue;
        }

        float rowTargetSum = 0.0;
        if (p.hasLabels != 0u)
        {
            float lts = 0.0;
            for (uint c = tid; c < p.cols; c += 256u) lts += dense_targets_buf[baseIdx + c];
            rowTargetSum = aidn_kd_reduce_sum(lts, tid);
        }

        for (uint c = tid; c < p.cols; c += 256u)
        {
            float zs = student_buf[baseIdx + c];
            float pST = exp((zs - maxS) * invTemp - logSumST);
            float pTT = exp((teacher_buf[baseIdx + c] - maxT) * invTemp - logSumTT);
            float g = softScale * (pST - pTT);
            if (p.hasLabels != 0u)
            {
                float pS1 = exp((zs - maxS) - logSumS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets_buf[baseIdx + c]);
            }
            if (p.addFlag != 0u) grad_student_buf[baseIdx + c] += g;
            else grad_student_buf[baseIdx + c] = g;
        }
    }
}
"u8);

    internal static string GlslKdFullBwdIndex => s_glslKdFullBwdIndex ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float student_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float teacher_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { int target_idx_buf[]; };
layout(std430, set = 0, binding = 3) readonly buffer B3 { float row_stats_buf[]; };
layout(std430, set = 0, binding = 4) readonly buffer B4 { float grad_out_buf[]; };
layout(std430, set = 0, binding = 5) buffer B5 { float grad_student_buf[]; };
layout(push_constant) uniform Params
{
    uint rows;
    uint cols;
    uint tempBits;
    uint invTempBits;
    uint alphaBits;
    uint softWeightBits;
    uint addFlag;
} p;
bool aidn_kd_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
void main()
{
    if (p.rows == 0u || p.cols == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    float temp = uintBitsToFloat(p.tempBits);
    float invTemp = uintBitsToFloat(p.invTempBits);
    float alphaVal = uintBitsToFloat(p.alphaBits);
    float softWeight = uintBitsToFloat(p.softWeightBits);
    float upstream = grad_out_buf[0] / float(p.rows);
    float softScale = upstream * softWeight * temp;
    float hardScale = upstream * alphaVal;
    float qnan = uintBitsToFloat(0x7fc00000u);

    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        uint baseIdx = row * p.cols;
        uint st = row * 6u;
        float maxS = row_stats_buf[st];
        float logSumST = row_stats_buf[st + 1u];
        float maxT = row_stats_buf[st + 2u];
        float logSumTT = row_stats_buf[st + 3u];
        float logSumS1 = row_stats_buf[st + 4u];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(maxT) || aidn_kd_isnan(upstream))
        {
            for (uint c = tid; c < p.cols; c += 256u)
            {
                grad_student_buf[baseIdx + c] = qnan;
            }
            continue;
        }

        int y = target_idx_buf[row];
        bool valid = (y >= 0 && uint(y) < p.cols);
        uint yu = valid ? uint(y) : 0u;

        for (uint c = tid; c < p.cols; c += 256u)
        {
            float zs = student_buf[baseIdx + c];
            float pST = exp((zs - maxS) * invTemp - logSumST);
            float pTT = exp((teacher_buf[baseIdx + c] - maxT) * invTemp - logSumTT);
            float g = softScale * (pST - pTT);
            if (valid)
            {
                float pS1 = exp((zs - maxS) - logSumS1);
                g += hardScale * (pS1 - ((c == yu) ? 1.0 : 0.0));
            }
            if (p.addFlag != 0u) grad_student_buf[baseIdx + c] += g;
            else grad_student_buf[baseIdx + c] = g;
        }
    }
}
"u8);

    internal static string GlslKdSparseFwdDense => s_glslKdSparseFwdDense ??= "#version 450\n" + DistillationLossComponents.CKernelDefines + GeneratedKernelUtf8.Decode(@"
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float student_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float top_probs_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { int top_idx_buf[]; };
layout(std430, set = 0, binding = 3) readonly buffer B3 { float dense_targets_buf[]; };
layout(std430, set = 0, binding = 4) buffer B4 { float row_stats_buf[]; };
layout(push_constant) uniform Params
{
    uint rows;
    uint cols;
    uint k;
    uint invTempBits;
    uint tempSqBits;
    uint alphaBits;
    uint softWeightBits;
    uint hasLabels;
    uint compOffset;
} p;
shared float sdata[256];
shared int s_topIdx[256];
shared float s_topProb[256];
shared uint s_bloom[64];
bool aidn_kd_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
bool aidn_kd_isneginf(float v)
{
    return floatBitsToUint(v) == 0xff800000u;
}
bool aidn_kd_nonfinite(float v)
{
    return (floatBitsToUint(v) & 0x7f800000u) == 0x7f800000u;
}
float aidn_kd_max(float a, float b)
{
    if (aidn_kd_isnan(a)) return a;
    if (aidn_kd_isnan(b)) return b;
    return (b > a) ? b : a;
}
float aidn_kd_reduce_sum(float val, uint tid)
{
    sdata[tid] = val;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] += sdata[tid + st];
        memoryBarrierShared();
        barrier();
    }
    float res = sdata[0];
    memoryBarrierShared();
    barrier();
    return res;
}
float aidn_kd_reduce_max(float val, uint tid)
{
    sdata[tid] = val;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + st]);
        memoryBarrierShared();
        barrier();
    }
    float res = sdata[0];
    memoryBarrierShared();
    barrier();
    return res;
}
void main()
{
    if (p.rows == 0u || p.cols == 0u || p.k == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    float negInf = uintBitsToFloat(0xff800000u);
    float qnan = uintBitsToFloat(0x7fc00000u);
    float invTemp = uintBitsToFloat(p.invTempBits);
    float tempSq = uintBitsToFloat(p.tempSqBits);
    float alphaVal = uintBitsToFloat(p.alphaBits);
    float softWeight = uintBitsToFloat(p.softWeightBits);

    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        uint baseIdx = row * p.cols;
        uint kBase = row * p.k;
        uint st = row * 8u;

        for (uint j = tid; j < p.k; j += 256u)
        {
            s_topIdx[j] = top_idx_buf[kBase + j];
            s_topProb[j] = top_probs_buf[kBase + j];
        }
        memoryBarrierShared();
        barrier();

        float lmaxS = negInf;
        for (uint c = tid; c < p.cols; c += 256u)
        {
            lmaxS = aidn_kd_max(lmaxS, student_buf[baseIdx + c]);
        }
        float maxS = aidn_kd_reduce_max(lmaxS, tid);

        if (aidn_kd_nonfinite(maxS))
        {
            if (tid == 0u)
            {
                for (uint sIdx = 0u; sIdx < 8u; ++sIdx) row_stats_buf[st + sIdx] = qnan;
                if (p.compOffset > 0u)
                {
                    uint cb = p.compOffset + row * KD_COUNT;
                    for (uint cIdx = 0u; cIdx < KD_ROWS; ++cIdx) row_stats_buf[cb + cIdx] = qnan;
                    row_stats_buf[cb + KD_HARD_CE] = (p.hasLabels != 0u) ? qnan : 0.0;
                    row_stats_buf[cb + KD_ROWS] = 1.0;
                    row_stats_buf[cb + KD_LABELED_ROWS] = (p.hasLabels != 0u) ? 1.0 : 0.0;
                }
            }
            memoryBarrierShared();
            barrier();
            continue;
        }

        float lsumST = 0.0;
        float lsumS1 = 0.0;
        for (uint c = tid; c < p.cols; c += 256u)
        {
            float zs = student_buf[baseIdx + c];
            lsumST += exp((zs - maxS) * invTemp);
            if (p.hasLabels != 0u) lsumS1 += exp(zs - maxS);
        }
        float logSumST = log(aidn_kd_reduce_sum(lsumST, tid));
        float logSumS1 = (p.hasLabels != 0u) ? log(aidn_kd_reduce_sum(lsumS1, tid)) : 0.0;

        float lmT = 0.0;
        float lsTop = 0.0;
        float ltopKl = 0.0;
        float lent = 0.0;
        for (uint j = tid; j < p.k; j += 256u)
        {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            if (idx >= 0 && uint(idx) < p.cols)
            {
                bool isFirst = true;
                for (uint m = 0u; m < j; m++)
                {
                    if (s_topIdx[m] == idx) { isFirst = false; break; }
                }
                float stuLog = (student_buf[baseIdx + uint(idx)] - maxS) * invTemp - logSumST;
                lmT += q;
                if (isFirst) lsTop += exp(stuLog);
                if (aidn_kd_isnan(q)) { ltopKl = qnan; lent = qnan; }
                else if (q > 0.0) ltopKl += q * (log(q) - stuLog);
                if (p.compOffset > 0u && q > 0.0) lent -= q * log(q);
            }
        }
        float mTeacher = aidn_kd_reduce_sum(lmT, tid);
        float sTop = aidn_kd_reduce_sum(lsTop, tid);
        float rowKl = aidn_kd_reduce_sum(ltopKl, tid);
        float entRow = (p.compOffset > 0u) ? aidn_kd_reduce_sum(lent, tid) : 0.0;

        float qTail = 0.0;
        float logSTail = negInf;
        if (p.k < p.cols)
        {
            qTail = aidn_kd_isnan(mTeacher) ? qnan : max(0.0, 1.0 - mTeacher);
            float fastTail = 1.0 - sTop;
            if (fastTail > 1e-2)
            {
                logSTail = log(fastTail);
            }
            else
            {
                for (uint b = tid; b < 64u; b += 256u) s_bloom[b] = 0u;
                memoryBarrierShared();
                barrier();
                if (tid == 0u)
                {
                    for (uint j = 0u; j < p.k; ++j)
                    {
                        int idx = s_topIdx[j];
                        if (idx >= 0 && uint(idx) < p.cols)
                        {
                            uint h = (uint(idx) * 2654435761u) >> 21u;
                            s_bloom[h >> 5u] |= (1u << (h & 31u));
                        }
                    }
                }
                memoryBarrierShared();
                barrier();

                float lmaxTail = negInf;
                for (uint c = tid; c < p.cols; c += 256u)
                {
                    uint h = (c * 2654435761u) >> 21u;
                    bool isTop = false;
                    if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u)
                    {
                        for (uint j = 0u; j < p.k; ++j)
                        {
                            if (s_topIdx[j] == int(c)) { isTop = true; break; }
                        }
                    }
                    if (!isTop)
                    {
                        float l = (student_buf[baseIdx + c] - maxS) * invTemp - logSumST;
                        lmaxTail = aidn_kd_max(lmaxTail, l);
                    }
                }
                float maxTailLog = aidn_kd_reduce_max(lmaxTail, tid);
                if (!aidn_kd_isneginf(maxTailLog) && !aidn_kd_isnan(maxTailLog))
                {
                    float ltailSum = 0.0;
                    for (uint c = tid; c < p.cols; c += 256u)
                    {
                        uint h = (c * 2654435761u) >> 21u;
                        bool isTop = false;
                        if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u)
                        {
                            for (uint j = 0u; j < p.k; ++j)
                            {
                                if (s_topIdx[j] == int(c)) { isTop = true; break; }
                            }
                        }
                        if (!isTop)
                        {
                            float l = (student_buf[baseIdx + c] - maxS) * invTemp - logSumST;
                            ltailSum += exp(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + log(aidn_kd_reduce_sum(ltailSum, tid));
                }
                else if (aidn_kd_isnan(maxTailLog))
                {
                    logSTail = qnan;
                }
            }
            if (aidn_kd_isnan(qTail)) rowKl = qnan;
            else if (qTail > 0.0) rowKl += qTail * (log(qTail) - logSTail);
            if (qTail > 0.0) entRow -= qTail * log(qTail);
        }

        float hardRow = 0.0;
        if (p.hasLabels != 0u)
        {
            float lhard = 0.0;
            for (uint c = tid; c < p.cols; c += 256u)
            {
                float tv = dense_targets_buf[baseIdx + c];
                if (aidn_kd_isnan(tv) || tv > 0.0 || tv < 0.0)
                {
                    lhard -= tv * ((student_buf[baseIdx + c] - maxS) - logSumS1);
                }
            }
            hardRow = aidn_kd_reduce_sum(lhard, tid);
        }

        if (tid == 0u)
        {
            row_stats_buf[st] = maxS;
            row_stats_buf[st + 1u] = logSumST;
            row_stats_buf[st + 2u] = logSumS1;
            row_stats_buf[st + 3u] = mTeacher;
            row_stats_buf[st + 4u] = qTail;
            row_stats_buf[st + 5u] = logSTail;
            row_stats_buf[st + 6u] = softWeight * (rowKl * tempSq) + alphaVal * hardRow;
            row_stats_buf[st + 7u] = 0.0;
            if (p.compOffset > 0u)
            {
                int topIdx = -1;
                float topQ = 0.0;
                for (uint j = 0u; j < p.k; ++j)
                {
                    int idx = s_topIdx[j];
                    float q = s_topProb[j];
                    if (idx >= 0 && uint(idx) < p.cols && (topIdx < 0 || q > topQ)) { topIdx = idx; topQ = q; }
                }
                float agreeRow = (topIdx >= 0 && student_buf[baseIdx + uint(topIdx)] == maxS) ? 1.0 : 0.0;
                if (p.compOffset > 0u)
                {
                    uint cb = p.compOffset + row * KD_COUNT;
                    row_stats_buf[cb + KD_SOFT_KL] = rowKl * tempSq;
                    row_stats_buf[cb + KD_HARD_CE] = (p.hasLabels != 0u) ? hardRow : 0.0;
                    row_stats_buf[cb + KD_ENTROPY] = entRow;
                    row_stats_buf[cb + KD_AGREEMENT] = agreeRow;
                    row_stats_buf[cb + KD_ROWS] = 1.0;
                    row_stats_buf[cb + KD_LABELED_ROWS] = (p.hasLabels != 0u) ? 1.0 : 0.0;
                }
            }
        }
        memoryBarrierShared();
        barrier();
    }
}
"u8);

    internal static string GlslKdSparseFwdIndex => s_glslKdSparseFwdIndex ??= "#version 450\n" + DistillationLossComponents.CKernelDefines + GeneratedKernelUtf8.Decode(@"
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float student_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float top_probs_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { int top_idx_buf[]; };
layout(std430, set = 0, binding = 3) readonly buffer B3 { int target_idx_buf[]; };
layout(std430, set = 0, binding = 4) buffer B4 { float row_stats_buf[]; };
layout(push_constant) uniform Params
{
    uint rows;
    uint cols;
    uint k;
    uint invTempBits;
    uint tempSqBits;
    uint alphaBits;
    uint softWeightBits;
    uint compOffset;
} p;
shared float sdata[256];
shared int s_topIdx[256];
shared float s_topProb[256];
shared uint s_bloom[64];
bool aidn_kd_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
bool aidn_kd_isneginf(float v)
{
    return floatBitsToUint(v) == 0xff800000u;
}
bool aidn_kd_nonfinite(float v)
{
    return (floatBitsToUint(v) & 0x7f800000u) == 0x7f800000u;
}
float aidn_kd_max(float a, float b)
{
    if (aidn_kd_isnan(a)) return a;
    if (aidn_kd_isnan(b)) return b;
    return (b > a) ? b : a;
}
float aidn_kd_reduce_sum(float val, uint tid)
{
    sdata[tid] = val;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] += sdata[tid + st];
        memoryBarrierShared();
        barrier();
    }
    float res = sdata[0];
    memoryBarrierShared();
    barrier();
    return res;
}
float aidn_kd_reduce_max(float val, uint tid)
{
    sdata[tid] = val;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + st]);
        memoryBarrierShared();
        barrier();
    }
    float res = sdata[0];
    memoryBarrierShared();
    barrier();
    return res;
}
void main()
{
    if (p.rows == 0u || p.cols == 0u || p.k == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    float negInf = uintBitsToFloat(0xff800000u);
    float qnan = uintBitsToFloat(0x7fc00000u);
    float invTemp = uintBitsToFloat(p.invTempBits);
    float tempSq = uintBitsToFloat(p.tempSqBits);
    float alphaVal = uintBitsToFloat(p.alphaBits);
    float softWeight = uintBitsToFloat(p.softWeightBits);

    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        uint baseIdx = row * p.cols;
        uint kBase = row * p.k;
        uint st = row * 8u;

        for (uint j = tid; j < p.k; j += 256u)
        {
            s_topIdx[j] = top_idx_buf[kBase + j];
            s_topProb[j] = top_probs_buf[kBase + j];
        }
        memoryBarrierShared();
        barrier();

        float lmaxS = negInf;
        for (uint c = tid; c < p.cols; c += 256u)
        {
            lmaxS = aidn_kd_max(lmaxS, student_buf[baseIdx + c]);
        }
        float maxS = aidn_kd_reduce_max(lmaxS, tid);

        if (aidn_kd_nonfinite(maxS))
        {
            if (tid == 0u)
            {
                for (uint sIdx = 0u; sIdx < 8u; ++sIdx) row_stats_buf[st + sIdx] = qnan;
                if (p.compOffset > 0u)
                {
                    uint cb = p.compOffset + row * KD_COUNT;
                    for (uint cIdx = 0u; cIdx < KD_ROWS; ++cIdx) row_stats_buf[cb + cIdx] = qnan;
                    row_stats_buf[cb + KD_HARD_CE] = (uint(target_idx_buf[row]) < p.cols) ? qnan : 0.0;
                    row_stats_buf[cb + KD_ROWS] = 1.0;
                    row_stats_buf[cb + KD_LABELED_ROWS] = (uint(target_idx_buf[row]) < p.cols) ? 1.0 : 0.0;
                }
            }
            memoryBarrierShared();
            barrier();
            continue;
        }

        float lsumST = 0.0;
        float lsumS1 = 0.0;
        for (uint c = tid; c < p.cols; c += 256u)
        {
            float zs = student_buf[baseIdx + c];
            lsumST += exp((zs - maxS) * invTemp);
            lsumS1 += exp(zs - maxS);
        }
        float logSumST = log(aidn_kd_reduce_sum(lsumST, tid));
        float logSumS1 = log(aidn_kd_reduce_sum(lsumS1, tid));

        float lmT = 0.0;
        float lsTop = 0.0;
        float ltopKl = 0.0;
        float lent = 0.0;
        for (uint j = tid; j < p.k; j += 256u)
        {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            if (idx >= 0 && uint(idx) < p.cols)
            {
                bool isFirst = true;
                for (uint m = 0u; m < j; m++)
                {
                    if (s_topIdx[m] == idx) { isFirst = false; break; }
                }
                float stuLog = (student_buf[baseIdx + uint(idx)] - maxS) * invTemp - logSumST;
                lmT += q;
                if (isFirst) lsTop += exp(stuLog);
                if (aidn_kd_isnan(q)) { ltopKl = qnan; lent = qnan; }
                else if (q > 0.0) ltopKl += q * (log(q) - stuLog);
                if (p.compOffset > 0u && q > 0.0) lent -= q * log(q);
            }
        }
        float mTeacher = aidn_kd_reduce_sum(lmT, tid);
        float sTop = aidn_kd_reduce_sum(lsTop, tid);
        float rowKl = aidn_kd_reduce_sum(ltopKl, tid);
        float entRow = (p.compOffset > 0u) ? aidn_kd_reduce_sum(lent, tid) : 0.0;

        float qTail = 0.0;
        float logSTail = negInf;
        if (p.k < p.cols)
        {
            qTail = aidn_kd_isnan(mTeacher) ? qnan : max(0.0, 1.0 - mTeacher);
            float fastTail = 1.0 - sTop;
            if (fastTail > 1e-2)
            {
                logSTail = log(fastTail);
            }
            else
            {
                for (uint b = tid; b < 64u; b += 256u) s_bloom[b] = 0u;
                memoryBarrierShared();
                barrier();
                if (tid == 0u)
                {
                    for (uint j = 0u; j < p.k; ++j)
                    {
                        int idx = s_topIdx[j];
                        if (idx >= 0 && uint(idx) < p.cols)
                        {
                            uint h = (uint(idx) * 2654435761u) >> 21u;
                            s_bloom[h >> 5u] |= (1u << (h & 31u));
                        }
                    }
                }
                memoryBarrierShared();
                barrier();

                float lmaxTail = negInf;
                for (uint c = tid; c < p.cols; c += 256u)
                {
                    uint h = (c * 2654435761u) >> 21u;
                    bool isTop = false;
                    if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u)
                    {
                        for (uint j = 0u; j < p.k; ++j)
                        {
                            if (s_topIdx[j] == int(c)) { isTop = true; break; }
                        }
                    }
                    if (!isTop)
                    {
                        float l = (student_buf[baseIdx + c] - maxS) * invTemp - logSumST;
                        lmaxTail = aidn_kd_max(lmaxTail, l);
                    }
                }
                float maxTailLog = aidn_kd_reduce_max(lmaxTail, tid);
                if (!aidn_kd_isneginf(maxTailLog) && !aidn_kd_isnan(maxTailLog))
                {
                    float ltailSum = 0.0;
                    for (uint c = tid; c < p.cols; c += 256u)
                    {
                        uint h = (c * 2654435761u) >> 21u;
                        bool isTop = false;
                        if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u)
                        {
                            for (uint j = 0u; j < p.k; ++j)
                            {
                                if (s_topIdx[j] == int(c)) { isTop = true; break; }
                            }
                        }
                        if (!isTop)
                        {
                            float l = (student_buf[baseIdx + c] - maxS) * invTemp - logSumST;
                            ltailSum += exp(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + log(aidn_kd_reduce_sum(ltailSum, tid));
                }
                else if (aidn_kd_isnan(maxTailLog))
                {
                    logSTail = qnan;
                }
            }
            if (aidn_kd_isnan(qTail)) rowKl = qnan;
            else if (qTail > 0.0) rowKl += qTail * (log(qTail) - logSTail);
            if (qTail > 0.0) entRow -= qTail * log(qTail);
        }

        if (tid == 0u)
        {
            int y = target_idx_buf[row];
            float hardRow = (y >= 0 && uint(y) < p.cols)
                ? -((student_buf[baseIdx + uint(y)] - maxS) - logSumS1)
                : 0.0;
            row_stats_buf[st] = maxS;
            row_stats_buf[st + 1u] = logSumST;
            row_stats_buf[st + 2u] = logSumS1;
            row_stats_buf[st + 3u] = mTeacher;
            row_stats_buf[st + 4u] = qTail;
            row_stats_buf[st + 5u] = logSTail;
            row_stats_buf[st + 6u] = softWeight * (rowKl * tempSq) + alphaVal * hardRow;
            row_stats_buf[st + 7u] = 0.0;
            if (p.compOffset > 0u)
            {
                int topIdx = -1;
                float topQ = 0.0;
                for (uint j = 0u; j < p.k; ++j)
                {
                    int idx = s_topIdx[j];
                    float q = s_topProb[j];
                    if (idx >= 0 && uint(idx) < p.cols && (topIdx < 0 || q > topQ)) { topIdx = idx; topQ = q; }
                }
                float agreeRow = (topIdx >= 0 && student_buf[baseIdx + uint(topIdx)] == maxS) ? 1.0 : 0.0;
                if (p.compOffset > 0u)
                {
                    uint cb = p.compOffset + row * KD_COUNT;
                    row_stats_buf[cb + KD_SOFT_KL] = rowKl * tempSq;
                    row_stats_buf[cb + KD_HARD_CE] = hardRow;
                    row_stats_buf[cb + KD_ENTROPY] = entRow;
                    row_stats_buf[cb + KD_AGREEMENT] = agreeRow;
                    row_stats_buf[cb + KD_ROWS] = 1.0;
                    row_stats_buf[cb + KD_LABELED_ROWS] = (uint(target_idx_buf[row]) < p.cols) ? 1.0 : 0.0;
                }
            }
        }
        memoryBarrierShared();
        barrier();
    }
}
"u8);

    internal static string GlslKdSparseBwdDense => s_glslKdSparseBwdDense ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float student_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float top_probs_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { int top_idx_buf[]; };
layout(std430, set = 0, binding = 3) readonly buffer B3 { float dense_targets_buf[]; };
layout(std430, set = 0, binding = 4) readonly buffer B4 { float row_stats_buf[]; };
layout(std430, set = 0, binding = 5) readonly buffer B5 { float grad_out_buf[]; };
layout(std430, set = 0, binding = 6) buffer B6 { float grad_student_buf[]; };
layout(push_constant) uniform Params
{
    uint rows;
    uint cols;
    uint k;
    uint tempBits;
    uint invTempBits;
    uint alphaBits;
    uint softWeightBits;
    uint hasLabels;
    uint addFlag;
} p;
shared float sdata[256];
shared int s_topIdx[256];
shared float s_topProb[256];
shared float s_prevDst[256];
bool aidn_kd_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
bool aidn_kd_isneginf(float v)
{
    return floatBitsToUint(v) == 0xff800000u;
}
float aidn_kd_reduce_sum(float val, uint tid)
{
    sdata[tid] = val;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] += sdata[tid + st];
        memoryBarrierShared();
        barrier();
    }
    float res = sdata[0];
    memoryBarrierShared();
    barrier();
    return res;
}
void main()
{
    if (p.rows == 0u || p.cols == 0u || p.k == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    float temp = uintBitsToFloat(p.tempBits);
    float invTemp = uintBitsToFloat(p.invTempBits);
    float alphaVal = uintBitsToFloat(p.alphaBits);
    float softWeight = uintBitsToFloat(p.softWeightBits);
    float upstream = grad_out_buf[0] / float(p.rows);
    float softScale = upstream * softWeight * temp;
    float hardScale = upstream * alphaVal;
    float qnan = uintBitsToFloat(0x7fc00000u);

    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        uint baseIdx = row * p.cols;
        uint kBase = row * p.k;
        uint st = row * 8u;

        float maxS = row_stats_buf[st];
        float logSumST = row_stats_buf[st + 1u];
        float logSumS1 = row_stats_buf[st + 2u];
        float mTeacher = row_stats_buf[st + 3u];
        float qTail = row_stats_buf[st + 4u];
        float logSTail = row_stats_buf[st + 5u];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream))
        {
            for (uint c = tid; c < p.cols; c += 256u)
            {
                grad_student_buf[baseIdx + c] = qnan;
            }
            memoryBarrierBuffer();
            memoryBarrierShared();
            barrier();
            continue;
        }

        for (uint j = tid; j < p.k; j += 256u)
        {
            int idx = top_idx_buf[kBase + j];
            s_topIdx[j] = idx;
            s_topProb[j] = top_probs_buf[kBase + j];
            s_prevDst[j] = (p.addFlag != 0u && idx >= 0 && uint(idx) < p.cols)
                ? grad_student_buf[baseIdx + uint(idx)]
                : 0.0;
        }
        memoryBarrierBuffer();
        memoryBarrierShared();
        barrier();

        float totalMass = (p.k == p.cols) ? mTeacher : (mTeacher + qTail);
        bool activeTail = (p.k < p.cols && qTail > 0.0 && !aidn_kd_isneginf(logSTail));

        float rowTargetSum = 0.0;
        if (p.hasLabels != 0u)
        {
            float lts = 0.0;
            for (uint c = tid; c < p.cols; c += 256u) lts += dense_targets_buf[baseIdx + c];
            rowTargetSum = aidn_kd_reduce_sum(lts, tid);
        }

        for (uint c = tid; c < p.cols; c += 256u)
        {
            float zs = student_buf[baseIdx + c];
            float l = (zs - maxS) * invTemp - logSumST;
            float pST = exp(l);
            float tailTarget = activeTail ? (qTail * exp(min(l - logSTail, 2.0))) : 0.0;
            float g = softScale * (totalMass * pST - tailTarget);
            if (p.hasLabels != 0u)
            {
                float pS1 = exp((zs - maxS) - logSumS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets_buf[baseIdx + c]);
            }
            if (p.addFlag != 0u) grad_student_buf[baseIdx + c] += g;
            else grad_student_buf[baseIdx + c] = g;
        }
        memoryBarrierBuffer();
        memoryBarrierShared();
        barrier();

        for (uint j = tid; j < p.k; j += 256u)
        {
            int ci = s_topIdx[j];
            if (ci >= 0 && uint(ci) < p.cols)
            {
                bool isFirst = true;
                float qSum = s_topProb[j];
                for (uint m = 0u; m < p.k; ++m)
                {
                    if (s_topIdx[m] == ci)
                    {
                        if (m < j) { isFirst = false; break; }
                        if (m > j) { qSum += s_topProb[m]; }
                    }
                }
                if (isFirst)
                {
                    uint c = uint(ci);
                    float zs = student_buf[baseIdx + c];
                    float pST = exp((zs - maxS) * invTemp - logSumST);
                    float g = softScale * (totalMass * pST - qSum);
                    if (p.hasLabels != 0u)
                    {
                        float pS1 = exp((zs - maxS) - logSumS1);
                        g += hardScale * (rowTargetSum * pS1 - dense_targets_buf[baseIdx + c]);
                    }
                    grad_student_buf[baseIdx + c] = s_prevDst[j] + g;
                }
            }
        }
        memoryBarrierBuffer();
        memoryBarrierShared();
        barrier();
    }
}
"u8);

    internal static string GlslKdSparseBwdIndex => s_glslKdSparseBwdIndex ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float student_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float top_probs_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { int top_idx_buf[]; };
layout(std430, set = 0, binding = 3) readonly buffer B3 { int target_idx_buf[]; };
layout(std430, set = 0, binding = 4) readonly buffer B4 { float row_stats_buf[]; };
layout(std430, set = 0, binding = 5) readonly buffer B5 { float grad_out_buf[]; };
layout(std430, set = 0, binding = 6) buffer B6 { float grad_student_buf[]; };
layout(push_constant) uniform Params
{
    uint rows;
    uint cols;
    uint k;
    uint tempBits;
    uint invTempBits;
    uint alphaBits;
    uint softWeightBits;
    uint addFlag;
} p;
shared int s_topIdx[256];
shared float s_topProb[256];
shared float s_prevDst[256];
bool aidn_kd_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
bool aidn_kd_isneginf(float v)
{
    return floatBitsToUint(v) == 0xff800000u;
}
void main()
{
    if (p.rows == 0u || p.cols == 0u || p.k == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    float temp = uintBitsToFloat(p.tempBits);
    float invTemp = uintBitsToFloat(p.invTempBits);
    float alphaVal = uintBitsToFloat(p.alphaBits);
    float softWeight = uintBitsToFloat(p.softWeightBits);
    float upstream = grad_out_buf[0] / float(p.rows);
    float softScale = upstream * softWeight * temp;
    float hardScale = upstream * alphaVal;
    float qnan = uintBitsToFloat(0x7fc00000u);

    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        uint baseIdx = row * p.cols;
        uint kBase = row * p.k;
        uint st = row * 8u;

        float maxS = row_stats_buf[st];
        float logSumST = row_stats_buf[st + 1u];
        float logSumS1 = row_stats_buf[st + 2u];
        float mTeacher = row_stats_buf[st + 3u];
        float qTail = row_stats_buf[st + 4u];
        float logSTail = row_stats_buf[st + 5u];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream))
        {
            for (uint c = tid; c < p.cols; c += 256u)
            {
                grad_student_buf[baseIdx + c] = qnan;
            }
            memoryBarrierBuffer();
            memoryBarrierShared();
            barrier();
            continue;
        }

        for (uint j = tid; j < p.k; j += 256u)
        {
            int idx = top_idx_buf[kBase + j];
            s_topIdx[j] = idx;
            s_topProb[j] = top_probs_buf[kBase + j];
            s_prevDst[j] = (p.addFlag != 0u && idx >= 0 && uint(idx) < p.cols)
                ? grad_student_buf[baseIdx + uint(idx)]
                : 0.0;
        }
        memoryBarrierBuffer();
        memoryBarrierShared();
        barrier();

        float totalMass = (p.k == p.cols) ? mTeacher : (mTeacher + qTail);
        bool activeTail = (p.k < p.cols && qTail > 0.0 && !aidn_kd_isneginf(logSTail));
        int y = target_idx_buf[row];
        bool valid = (y >= 0 && uint(y) < p.cols);
        uint yu = valid ? uint(y) : 0u;

        for (uint c = tid; c < p.cols; c += 256u)
        {
            float zs = student_buf[baseIdx + c];
            float l = (zs - maxS) * invTemp - logSumST;
            float pST = exp(l);
            float tailTarget = activeTail ? (qTail * exp(min(l - logSTail, 2.0))) : 0.0;
            float g = softScale * (totalMass * pST - tailTarget);
            if (valid)
            {
                float pS1 = exp((zs - maxS) - logSumS1);
                g += hardScale * (pS1 - ((c == yu) ? 1.0 : 0.0));
            }
            if (p.addFlag != 0u) grad_student_buf[baseIdx + c] += g;
            else grad_student_buf[baseIdx + c] = g;
        }
        memoryBarrierBuffer();
        memoryBarrierShared();
        barrier();

        for (uint j = tid; j < p.k; j += 256u)
        {
            int ci = s_topIdx[j];
            if (ci >= 0 && uint(ci) < p.cols)
            {
                bool isFirst = true;
                float qSum = s_topProb[j];
                for (uint m = 0u; m < p.k; ++m)
                {
                    if (s_topIdx[m] == ci)
                    {
                        if (m < j) { isFirst = false; break; }
                        if (m > j) { qSum += s_topProb[m]; }
                    }
                }
                if (isFirst)
                {
                    uint c = uint(ci);
                    float zs = student_buf[baseIdx + c];
                    float pST = exp((zs - maxS) * invTemp - logSumST);
                    float g = softScale * (totalMass * pST - qSum);
                    if (valid)
                    {
                        float pS1 = exp((zs - maxS) - logSumS1);
                        g += hardScale * (pS1 - ((c == yu) ? 1.0 : 0.0));
                    }
                    grad_student_buf[baseIdx + c] = s_prevDst[j] + g;
                }
            }
        }
        memoryBarrierBuffer();
        memoryBarrierShared();
        barrier();
    }
}
"u8);

    internal static string GlslKdTempSoftmaxTopK => s_glslKdTempSoftmaxTopK ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float logits_buf[]; };
layout(std430, set = 0, binding = 1) buffer B1 { float top_probs_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { int top_idx_buf[]; };
layout(push_constant) uniform Params
{
    uint rows;
    uint cols;
    uint k;
    uint invTempBits;
} p;
shared float sdata[256];
shared float s_val[256];
shared int s_idx[256];
bool aidn_kd_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
bool aidn_kd_nonfinite(float v)
{
    return (floatBitsToUint(v) & 0x7f800000u) == 0x7f800000u;
}
float aidn_kd_max(float a, float b)
{
    if (aidn_kd_isnan(a)) return a;
    if (aidn_kd_isnan(b)) return b;
    return (b > a) ? b : a;
}
float aidn_kd_reduce_sum(float val, uint tid)
{
    sdata[tid] = val;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] += sdata[tid + st];
        memoryBarrierShared();
        barrier();
    }
    float res = sdata[0];
    memoryBarrierShared();
    barrier();
    return res;
}
float aidn_kd_reduce_max(float val, uint tid)
{
    sdata[tid] = val;
    memoryBarrierShared();
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + st]);
        memoryBarrierShared();
        barrier();
    }
    float res = sdata[0];
    memoryBarrierShared();
    barrier();
    return res;
}
bool aidn_kd_topk_before(float va, int ia, float vb, int ib)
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
void main()
{
    if (p.rows == 0u || p.cols == 0u || p.k == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    float negInf = uintBitsToFloat(0xff800000u);
    float qnan = uintBitsToFloat(0x7fc00000u);
    float invTemp = uintBitsToFloat(p.invTempBits);

    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        uint baseIdx = row * p.cols;
        float myVal[8];
        int myIdx[8];
        int myCount = 0;
        int myTotal = 0;
        float lmax = negInf;

        for (uint c = tid; c < p.cols; c += 256u)
        {
            float v = logits_buf[baseIdx + c];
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

        float maxZ = aidn_kd_reduce_max(lmax, tid);
        float logSum;
        if (aidn_kd_nonfinite(maxZ))
        {
            logSum = qnan;
        }
        else
        {
            float lsum = 0.0;
            for (uint c = tid; c < p.cols; c += 256u)
            {
                lsum += exp((logits_buf[baseIdx + c] - maxZ) * invTemp);
            }
            logSum = log(aidn_kd_reduce_sum(lsum, tid));
        }

        int head = 0;
        int popped = 0;
        uint outBase = row * p.k;

        for (uint step = 0u; step < p.k; ++step)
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
            memoryBarrierShared();
            barrier();

            for (uint st = 128u; st > 0u; st >>= 1u)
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
                memoryBarrierShared();
                barrier();
            }

            float winVal = s_val[0];
            int winIdx = s_idx[0];
            if (tid == 0u)
            {
                top_idx_buf[outBase + step] = winIdx;
                top_probs_buf[outBase + step] = (aidn_kd_isnan(winVal) || aidn_kd_isnan(logSum))
                    ? qnan
                    : exp((winVal - maxZ) * invTemp - logSum);
            }
            memoryBarrierShared();
            barrier();

            if (head < myCount && myIdx[head] == winIdx)
            {
                head++;
                popped++;
                if (head == myCount && popped < myTotal)
                {
                    head = 0;
                    myCount = 0;
                    for (uint c = tid; c < p.cols; c += 256u)
                    {
                        float v = logits_buf[baseIdx + c];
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
"u8);

    // Gradient of the sparse Top-K + tail-bucket KL with respect to the teacher's Top-K probabilities:
    // dKL/dq_j = (log q_j + 1 - log p_j) - (log q_tail + 1 - log p_tail), scaled by upstream * softWeight * T^2.
    // One invocation per (row, slot) in a grid-stride loop; the row statistics come from the sparse forward.
    internal static string GlslKdSparseBwdTeacher => s_glslKdSparseBwdTeacher ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float student_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float top_probs_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { int top_idx_buf[]; };
layout(std430, set = 0, binding = 3) readonly buffer B3 { float row_stats_buf[]; };
layout(std430, set = 0, binding = 4) readonly buffer B4 { float grad_out_buf[]; };
layout(std430, set = 0, binding = 5) buffer B5 { float grad_top_probs_buf[]; };
layout(push_constant) uniform Params
{
    uint rows;
    uint cols;
    uint k;
    uint invTempBits;
    uint softWeightTempSqBits;
    uint addFlag;
} p;
bool aidn_kd_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
void main()
{
    if (p.rows == 0u || p.cols == 0u || p.k == 0u) return;
    float invTemp = uintBitsToFloat(p.invTempBits);
    float upstream = grad_out_buf[0] / float(p.rows);
    float scale = upstream * uintBitsToFloat(p.softWeightTempSqBits);
    float qnan = uintBitsToFloat(0x7fc00000u);
    uint total = p.rows * p.k;
    uint stride = gl_NumWorkGroups.x * 256u;
    for (uint i = gl_GlobalInvocationID.x; i < total; i += stride)
    {
        uint row = i / p.k;
        uint st = row * 8u;
        float maxS = row_stats_buf[st];
        float logSumST = row_stats_buf[st + 1u];
        float mTeacher = row_stats_buf[st + 3u];
        float qTail = row_stats_buf[st + 4u];
        float logSTail = row_stats_buf[st + 5u];
        float g;
        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream))
        {
            g = qnan;
        }
        else
        {
            float tailTerm = (p.k < p.cols && mTeacher < 1.0 && qTail > 0.0) ? (log(qTail) + 1.0 - logSTail) : 0.0;
            float q = top_probs_buf[i];
            int idx = top_idx_buf[i];
            float topTerm = 0.0;
            if (q > 0.0 && idx >= 0 && uint(idx) < p.cols)
            {
                float logP = (student_buf[row * p.cols + uint(idx)] - maxS) * invTemp - logSumST;
                topTerm = log(q) + 1.0 - logP;
            }
            g = scale * (topTerm - tailTerm);
        }
        if (p.addFlag != 0u) grad_top_probs_buf[i] += g;
        else grad_top_probs_buf[i] = g;
    }
}
"u8);

    private static int ComputeVulkanKdWorkgroups(int rows)
        => Math.Min(4096, Math.Max(1, rows));

    private static bool IsInvalidVulkanTemperature(float temperature)
        => float.IsNaN(temperature) || temperature <= 0f || float.IsInfinity(temperature);

    private bool ExceedsVulkanKdStorageLimits(long totalElements, long secondaryElements)
    {
        if (totalElements > uint.MaxValue || secondaryElements > uint.MaxValue)
            return true;
        ulong maxBytes = _device.Limits.maxStorageBufferRange;
        return (ulong)totalElements * sizeof(float) > maxBytes
            || (ulong)secondaryElements * sizeof(float) > maxBytes;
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
        float alpha,
        int componentOffset,
        IGpuBuffer? inlineAccumulator)
    {
        if (inlineAccumulator is not null) return false;
        if (rows <= 0 || cols <= 0 || IsInvalidVulkanTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;

        int workgroups = ComputeVulkanKdWorkgroups(rows);
        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        uint pushBytes = hasLabels && trueTargetIndices is not null ? 7u * sizeof(uint) : 8u * sizeof(uint);
        if (!CanLaunchGeneratedFused(4, pushBytes, workgroups)
            || !CanLaunchGeneratedFused(2, 3u * sizeof(uint), 1))
        {
            return false;
        }

        long total = (long)rows * cols;
        long statsElements = (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows;
        if (componentOffset < 0 || (componentOffset > 0 && componentOffset < statsElements))
            return false;
        if (componentOffset > 0)
            statsElements = (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows;
        if (ExceedsVulkanKdStorageLimits(total, statsElements))
            return false;

        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, statsElements, nameof(rowStats));
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            GlslNaryOp(
                GlslKdFullFwdIndex,
                new[] { studentLogits, teacherLogits, trueTargetIndices, rowStats },
                workgroups * GeneratedFusedWorkgroupSize,
                new[] { (uint)rows, (uint)cols, FloatBits(invTemp), FloatBits(tempSq), FloatBits(effAlpha), FloatBits(softWeight), (uint)componentOffset },
                GeneratedFusedWorkgroupSize);
        }
        else
        {
            if (hasLabels && trueTargets is not null)
                GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
            IGpuBuffer denseBuf = hasLabels && trueTargets is not null ? trueTargets : studentLogits;
            GlslNaryOp(
                GlslKdFullFwdDense,
                new[] { studentLogits, teacherLogits, denseBuf, rowStats },
                workgroups * GeneratedFusedWorkgroupSize,
                new[] { (uint)rows, (uint)cols, FloatBits(invTemp), FloatBits(tempSq), FloatBits(effAlpha), FloatBits(softWeight), hasLabels ? 1u : 0u, (uint)componentOffset },
                GeneratedFusedWorkgroupSize);
        }

        GlslNaryOp(
            GlslKdReduceLossStrided,
            new[] { rowStats, lossOut },
            GeneratedFusedWorkgroupSize,
            new[]
            {
                (uint)rows,
                (uint)KnowledgeDistillationKernelLimits.FullRowStatsStride,
                (uint)KnowledgeDistillationKernelLimits.FullRowLossSlot
            },
            GeneratedFusedWorkgroupSize);
        return true;
    }

    bool IKnowledgeDistillationBackend.TryAccumulateDistillationComponents(
        IGpuBuffer rowStats,
        int componentOffset,
        int rows,
        IGpuBuffer accumulator)
    {
        if (rows <= 0 || componentOffset <= 0 || !CanLaunchGeneratedFused(2, 2u * sizeof(uint), 1))
            return false;
        long statsElements = (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows;
        if (ExceedsVulkanKdStorageLimits(statsElements, statsElements))
            return false;

        GpuBufferCapacity.Require(rowStats, statsElements, nameof(rowStats));
        GpuBufferCapacity.Require(accumulator, KnowledgeDistillationKernelLimits.ComponentStride, nameof(accumulator));
        GlslNaryOp(
            GlslKdAccumulateComponents,
            new[] { rowStats, accumulator },
            GeneratedFusedWorkgroupSize,
            new[] { (uint)rows, (uint)componentOffset },
            GeneratedFusedWorkgroupSize);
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
        if (rows <= 0 || cols <= 0 || IsInvalidVulkanTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;

        int workgroups = ComputeVulkanKdWorkgroups(rows);
        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        uint pushBytes = hasLabels && trueTargetIndices is not null ? 7u * sizeof(uint) : 8u * sizeof(uint);
        if (!CanLaunchGeneratedFused(6, pushBytes, workgroups))
            return false;

        long total = (long)rows * cols;
        long statsElements = (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows;
        if (ExceedsVulkanKdStorageLimits(total, statsElements))
            return false;

        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, statsElements, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradStudentLogits, total, nameof(gradStudentLogits));

        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        uint addFlag = add ? 1u : 0u;

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            GlslNaryOp(
                GlslKdFullBwdIndex,
                new[] { studentLogits, teacherLogits, trueTargetIndices, rowStats, gradOutput, gradStudentLogits },
                workgroups * GeneratedFusedWorkgroupSize,
                new[] { (uint)rows, (uint)cols, FloatBits(temperature), FloatBits(invTemp), FloatBits(effAlpha), FloatBits(softWeight), addFlag },
                GeneratedFusedWorkgroupSize);
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        IGpuBuffer denseBuf = hasLabels && trueTargets is not null ? trueTargets : studentLogits;
        GlslNaryOp(
            GlslKdFullBwdDense,
            new[] { studentLogits, teacherLogits, denseBuf, rowStats, gradOutput, gradStudentLogits },
            workgroups * GeneratedFusedWorkgroupSize,
            new[] { (uint)rows, (uint)cols, FloatBits(temperature), FloatBits(invTemp), FloatBits(effAlpha), FloatBits(softWeight), hasLabels ? 1u : 0u, addFlag },
            GeneratedFusedWorkgroupSize);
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
        if (inlineAccumulator is not null) return false;
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || IsInvalidVulkanTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
        {
            return false;
        }

        int workgroups = ComputeVulkanKdWorkgroups(rows);
        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        uint pushBytes = hasLabels && trueTargetIndices is not null ? 8u * sizeof(uint) : 9u * sizeof(uint);
        if (!CanLaunchGeneratedFused(5, pushBytes, workgroups)
            || !CanLaunchGeneratedFused(2, 3u * sizeof(uint), 1))
        {
            return false;
        }

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        long statsElements = (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows;
        if (componentOffset < 0 || (componentOffset > 0 && componentOffset < statsElements))
            return false;
        if (componentOffset > 0)
            statsElements = (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows;
        if (ExceedsVulkanKdStorageLimits(total, statsElements))
            return false;

        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, statsElements, nameof(rowStats));
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            GlslNaryOp(
                GlslKdSparseFwdIndex,
                new[] { studentLogits, teacherTopProbs, teacherTopIndices, trueTargetIndices, rowStats },
                workgroups * GeneratedFusedWorkgroupSize,
                new[] { (uint)rows, (uint)cols, (uint)k, FloatBits(invTemp), FloatBits(tempSq), FloatBits(effAlpha), FloatBits(softWeight), (uint)componentOffset },
                GeneratedFusedWorkgroupSize);
        }
        else
        {
            if (hasLabels && trueTargets is not null)
                GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
            IGpuBuffer denseBuf = hasLabels && trueTargets is not null ? trueTargets : studentLogits;
            GlslNaryOp(
                GlslKdSparseFwdDense,
                new[] { studentLogits, teacherTopProbs, teacherTopIndices, denseBuf, rowStats },
                workgroups * GeneratedFusedWorkgroupSize,
                new[] { (uint)rows, (uint)cols, (uint)k, FloatBits(invTemp), FloatBits(tempSq), FloatBits(effAlpha), FloatBits(softWeight), hasLabels ? 1u : 0u, (uint)componentOffset },
                GeneratedFusedWorkgroupSize);
        }

        GlslNaryOp(
            GlslKdReduceLossStrided,
            new[] { rowStats, lossOut },
            GeneratedFusedWorkgroupSize,
            new[]
            {
                (uint)rows,
                (uint)KnowledgeDistillationKernelLimits.SparseRowStatsStride,
                (uint)KnowledgeDistillationKernelLimits.SparseRowLossSlot
            },
            GeneratedFusedWorkgroupSize);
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
            || IsInvalidVulkanTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
        {
            return false;
        }

        int workgroups = ComputeVulkanKdWorkgroups(rows);
        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        uint pushBytes = hasLabels && trueTargetIndices is not null ? 8u * sizeof(uint) : 9u * sizeof(uint);
        if (!CanLaunchGeneratedFused(7, pushBytes, workgroups))
            return false;

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        long statsElements = (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows;
        if (ExceedsVulkanKdStorageLimits(total, statsElements))
            return false;

        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, statsElements, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradStudentLogits, total, nameof(gradStudentLogits));

        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        uint addFlag = add ? 1u : 0u;

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            GlslNaryOp(
                GlslKdSparseBwdIndex,
                new[] { studentLogits, teacherTopProbs, teacherTopIndices, trueTargetIndices, rowStats, gradOutput, gradStudentLogits },
                workgroups * GeneratedFusedWorkgroupSize,
                new[] { (uint)rows, (uint)cols, (uint)k, FloatBits(temperature), FloatBits(invTemp), FloatBits(effAlpha), FloatBits(softWeight), addFlag },
                GeneratedFusedWorkgroupSize);
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        IGpuBuffer denseBuf = hasLabels && trueTargets is not null ? trueTargets : studentLogits;
        GlslNaryOp(
            GlslKdSparseBwdDense,
            new[] { studentLogits, teacherTopProbs, teacherTopIndices, denseBuf, rowStats, gradOutput, gradStudentLogits },
            workgroups * GeneratedFusedWorkgroupSize,
            new[] { (uint)rows, (uint)cols, (uint)k, FloatBits(temperature), FloatBits(invTemp), FloatBits(effAlpha), FloatBits(softWeight), hasLabels ? 1u : 0u, addFlag },
            GeneratedFusedWorkgroupSize);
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
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK || IsInvalidVulkanTemperature(temperature))
            return false;

        int workgroups = ComputeVulkanKdWorkgroups(rows);
        if (!CanLaunchGeneratedFused(3, 4u * sizeof(uint), workgroups))
            return false;

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        if (ExceedsVulkanKdStorageLimits(total, topTotal))
            return false;

        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(topProbs, topTotal, nameof(topProbs));
        GpuBufferCapacity.Require(topIndices, topTotal, nameof(topIndices));

        GlslNaryOp(
            GlslKdTempSoftmaxTopK,
            new[] { logits, topProbs, topIndices },
            workgroups * GeneratedFusedWorkgroupSize,
            new[] { (uint)rows, (uint)cols, (uint)k, FloatBits(1f / temperature) },
            GeneratedFusedWorkgroupSize);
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
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || IsInvalidVulkanTemperature(temperature) || float.IsNaN(softWeight) || float.IsInfinity(softWeight))
        {
            return false;
        }

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        long statsElements = (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows;
        if (ExceedsVulkanKdStorageLimits(total, Math.Max(topTotal, statsElements)))
            return false;
        int workgroups = (int)Math.Min(4096L, Math.Max(1L, (topTotal + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize));
        if (!CanLaunchGeneratedFused(6, 6u * sizeof(uint), workgroups))
            return false;

        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, statsElements, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradTeacherTopProbs, topTotal, nameof(gradTeacherTopProbs));

        GlslNaryOp(
            GlslKdSparseBwdTeacher,
            new[] { studentLogits, teacherTopProbs, teacherTopIndices, rowStats, gradOutput, gradTeacherTopProbs },
            workgroups * GeneratedFusedWorkgroupSize,
            new[] { (uint)rows, (uint)cols, (uint)k, FloatBits(1f / temperature), FloatBits(softWeight * temperature * temperature), add ? 1u : 0u },
            GeneratedFusedWorkgroupSize);
        return true;
    }
}
