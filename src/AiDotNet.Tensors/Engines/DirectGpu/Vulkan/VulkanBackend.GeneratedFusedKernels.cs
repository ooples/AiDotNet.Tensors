// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

public sealed unsafe partial class VulkanBackend
{
    private const int GeneratedFusedWorkgroupSize = 256;
    private const int MaxRmsNormRopeHeadDim = 2048;

    private static string? s_glslFusedRmsNormResidual;
    private static string? s_glslFusedLayerNormResidual;
    private static string? s_glslFusedBiasActivationRow;
    private static string? s_glslFusedRotarySplitHalf;
    private static string? s_glslFusedRmsNormResidualRope;
    private static string? s_glslFusedLogSoftmaxCeFwd;
    private static string? s_glslFusedLogSoftmaxCeBwd;
    private static string? s_glslAccumFiniteFlag;
    private static string? s_glslPredicatedHaltingMask;
    private static string? s_glslPredicatedTopKMask;
    private static string? s_glslDeviceScalarAdamW;

    private static string GlslFusedRmsNormResidual => s_glslFusedRmsNormResidual ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float x_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float res_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { float gamma_buf[]; };
layout(std430, set = 0, binding = 3) buffer B3 { float out_buf[]; };
layout(std430, set = 0, binding = 4) buffer B4 { float rms_buf[]; };
layout(push_constant) uniform Params { uint rows; uint cols; uint epsBits; } p;
shared float sdata[256];
void main()
{
    uint r = gl_WorkGroupID.x;
    if (r >= p.rows || p.cols == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    uint baseIdx = r * p.cols;
    float localSq = 0.0;
    for (uint c = tid; c < p.cols; c += 256u)
    {
        float s = x_buf[baseIdx + c] + res_buf[baseIdx + c];
        localSq += s * s;
    }
    sdata[tid] = localSq;
    memoryBarrierShared();
    barrier();
    for (uint stride = 128u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        memoryBarrierShared();
        barrier();
    }
    float rms = sqrt(sdata[0] / float(p.cols) + uintBitsToFloat(p.epsBits));
    if (tid == 0u) rms_buf[r] = rms;
    float invRms = 1.0 / rms;
    for (uint c = tid; c < p.cols; c += 256u)
    {
        float s = x_buf[baseIdx + c] + res_buf[baseIdx + c];
        out_buf[baseIdx + c] = s * invRms * gamma_buf[c];
    }
}
"u8);

    private static string GlslFusedLayerNormResidual => s_glslFusedLayerNormResidual ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float x_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float res_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { float gamma_buf[]; };
layout(std430, set = 0, binding = 3) readonly buffer B3 { float beta_buf[]; };
layout(std430, set = 0, binding = 4) buffer B4 { float out_buf[]; };
layout(std430, set = 0, binding = 5) buffer B5 { float mean_buf[]; };
layout(std430, set = 0, binding = 6) buffer B6 { float invstd_buf[]; };
layout(push_constant) uniform Params { uint rows; uint cols; uint epsBits; } p;
shared float sdata[256];
void main()
{
    uint r = gl_WorkGroupID.x;
    if (r >= p.rows || p.cols == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    uint baseIdx = r * p.cols;
    float invCols = 1.0 / float(p.cols);
    float localSum = 0.0;
    for (uint c = tid; c < p.cols; c += 256u)
    {
        localSum += x_buf[baseIdx + c] + res_buf[baseIdx + c];
    }
    sdata[tid] = localSum;
    memoryBarrierShared();
    barrier();
    for (uint stride = 128u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        memoryBarrierShared();
        barrier();
    }
    float mean = sdata[0] * invCols;
    memoryBarrierShared();
    barrier();
    float localVar = 0.0;
    for (uint c = tid; c < p.cols; c += 256u)
    {
        float d = (x_buf[baseIdx + c] + res_buf[baseIdx + c]) - mean;
        localVar += d * d;
    }
    sdata[tid] = localVar;
    memoryBarrierShared();
    barrier();
    for (uint stride = 128u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        memoryBarrierShared();
        barrier();
    }
    float invStd = 1.0 / sqrt(sdata[0] * invCols + uintBitsToFloat(p.epsBits));
    if (tid == 0u)
    {
        mean_buf[r] = mean;
        invstd_buf[r] = invStd;
    }
    for (uint c = tid; c < p.cols; c += 256u)
    {
        float norm = ((x_buf[baseIdx + c] + res_buf[baseIdx + c]) - mean) * invStd;
        out_buf[baseIdx + c] = norm * gamma_buf[c] + beta_buf[c];
    }
}
"u8);

    private static string GlslFusedBiasActivationRow => s_glslFusedBiasActivationRow ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float x_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float bias_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { float out_buf[]; };
layout(push_constant) uniform Params { uint total; uint cols; uint actKind; } p;
float aidn_tanh_safe(float x)
{
    if (x > 20.0) return 1.0;
    if (x < -20.0) return -1.0;
    return tanh(x);
}
void main()
{
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= p.total || p.cols == 0u) return;
    uint c = idx % p.cols;
    float z = x_buf[idx] + bias_buf[c];
    float y = z;
    if (p.actKind == 1u) y = max(z, 0.0);
    else if (p.actKind == 2u) y = 0.5 * z * (1.0 + aidn_tanh_safe(0.7978845608 * (z + 0.044715 * z * z * z)));
    else if (p.actKind == 3u) y = z / (1.0 + exp(-z));
    else if (p.actKind == 4u) y = 1.0 / (1.0 + exp(-z));
    else if (p.actKind == 5u) y = aidn_tanh_safe(z);
    out_buf[idx] = y;
}
"u8);

    private static string GlslFusedRotarySplitHalf => s_glslFusedRotarySplitHalf ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float x_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float cos_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { float sin_buf[]; };
layout(std430, set = 0, binding = 3) buffer B3 { float out_buf[]; };
layout(push_constant) uniform Params { uint outerCount; uint seqLen; uint headDim; uint trigStride; uint sinSignBits; } p;
void main()
{
    uint halfDim = p.headDim >> 1u;
    uint totalPairs = p.outerCount * p.seqLen * halfDim;
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= totalPairs || halfDim == 0u || p.seqLen == 0u) return;
    uint i = idx % halfDim;
    uint rem = idx / halfDim;
    uint s = rem % p.seqLen;
    uint o = rem / p.seqLen;
    uint baseIdx = (o * p.seqLen + s) * p.headDim;
    uint trigIdx = s * p.trigStride + i;
    float cv = cos_buf[trigIdx];
    float sv = sin_buf[trigIdx] * uintBitsToFloat(p.sinSignBits);
    float a = x_buf[baseIdx + i];
    float b = x_buf[baseIdx + halfDim + i];
    out_buf[baseIdx + i] = a * cv - b * sv;
    out_buf[baseIdx + halfDim + i] = b * cv + a * sv;
}
"u8);

    private static string GlslFusedRmsNormResidualRope => s_glslFusedRmsNormResidualRope ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float x_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float res_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { float gamma_buf[]; };
layout(std430, set = 0, binding = 3) readonly buffer B3 { float cos_buf[]; };
layout(std430, set = 0, binding = 4) readonly buffer B4 { float sin_buf[]; };
layout(std430, set = 0, binding = 5) buffer B5 { float rope_buf[]; };
layout(push_constant) uniform Params { uint rows; uint seqLen; uint headDim; uint trigStride; uint epsBits; } p;
shared float sdata[256];
shared float s_norm[2048];
void main()
{
    uint row = gl_WorkGroupID.x;
    if (row >= p.rows || p.headDim == 0u || p.headDim > 2048u || p.seqLen == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    uint baseIdx = row * p.headDim;
    float localSq = 0.0;
    for (uint c = tid; c < p.headDim; c += 256u)
    {
        float v = x_buf[baseIdx + c] + res_buf[baseIdx + c];
        localSq += v * v;
    }
    sdata[tid] = localSq;
    memoryBarrierShared();
    barrier();
    for (uint stride = 128u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        memoryBarrierShared();
        barrier();
    }
    float invRms = 1.0 / sqrt(sdata[0] / float(p.headDim) + uintBitsToFloat(p.epsBits));
    for (uint c = tid; c < p.headDim; c += 256u)
    {
        s_norm[c] = (x_buf[baseIdx + c] + res_buf[baseIdx + c]) * invRms * gamma_buf[c];
    }
    memoryBarrierShared();
    barrier();
    uint halfDim = p.headDim >> 1u;
    uint s = row % p.seqLen;
    uint trigBase = s * p.trigStride;
    for (uint i = tid; i < halfDim; i += 256u)
    {
        float a = s_norm[i];
        float b = s_norm[halfDim + i];
        float cv = cos_buf[trigBase + i];
        float sv = sin_buf[trigBase + i];
        rope_buf[baseIdx + i] = a * cv - b * sv;
        rope_buf[baseIdx + halfDim + i] = b * cv + a * sv;
    }
}
"u8);

    private static string GlslFusedLogSoftmaxCeFwd => s_glslFusedLogSoftmaxCeFwd ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float logits_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float tprobs_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { float rmax_buf[]; };
layout(std430, set = 0, binding = 3) buffer B3 { float rlse_buf[]; };
layout(std430, set = 0, binding = 4) buffer B4 { float rloss_buf[]; };
layout(std430, set = 0, binding = 5) buffer B5 { float ractive_buf[]; };
layout(push_constant) uniform Params { uint rows; uint cols; } p;
shared float sdata0[256];
shared float sdata1[256];
void main()
{
    uint r = gl_WorkGroupID.x;
    if (r >= p.rows || p.cols == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    uint baseIdx = r * p.cols;
    float localMax = logits_buf[baseIdx];
    for (uint c = tid; c < p.cols; c += 256u)
    {
        localMax = max(localMax, logits_buf[baseIdx + c]);
    }
    sdata0[tid] = localMax;
    memoryBarrierShared();
    barrier();
    for (uint stride = 128u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride) sdata0[tid] = max(sdata0[tid], sdata0[tid + stride]);
        memoryBarrierShared();
        barrier();
    }
    float rmax = sdata0[0];
    memoryBarrierShared();
    barrier();

    float localExp = 0.0;
    for (uint c = tid; c < p.cols; c += 256u)
    {
        localExp += exp(logits_buf[baseIdx + c] - rmax);
    }
    sdata0[tid] = localExp;
    memoryBarrierShared();
    barrier();
    for (uint stride = 128u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride) sdata0[tid] += sdata0[tid + stride];
        memoryBarrierShared();
        barrier();
    }
    float shiftedLse = log(sdata0[0]);
    memoryBarrierShared();
    barrier();

    float localLoss = 0.0;
    float localMass = 0.0;
    for (uint c = tid; c < p.cols; c += 256u)
    {
        float t = tprobs_buf[baseIdx + c];
        if (t != 0.0)
        {
            localMass += abs(t);
            localLoss += -t * ((logits_buf[baseIdx + c] - rmax) - shiftedLse);
        }
    }
    sdata0[tid] = localLoss;
    sdata1[tid] = localMass;
    memoryBarrierShared();
    barrier();
    for (uint stride = 128u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride)
        {
            sdata0[tid] += sdata0[tid + stride];
            sdata1[tid] += sdata1[tid + stride];
        }
        memoryBarrierShared();
        barrier();
    }
    if (tid == 0u)
    {
        float rowLoss = sdata0[0];
        float rowMass = sdata1[0];
        rmax_buf[r] = rmax;
        rlse_buf[r] = shiftedLse;
        rloss_buf[r] = (rowMass > 0.0) ? rowLoss : 0.0;
        ractive_buf[r] = (rowMass > 0.0) ? 1.0 : 0.0;
    }
}
"u8);

    private static string GlslFusedLogSoftmaxCeBwd => s_glslFusedLogSoftmaxCeBwd ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float grad_out_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float logits_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { float tprobs_buf[]; };
layout(std430, set = 0, binding = 3) readonly buffer B3 { float rmax_buf[]; };
layout(std430, set = 0, binding = 4) readonly buffer B4 { float rlse_buf[]; };
layout(std430, set = 0, binding = 5) buffer B5 { float grad_logits_buf[]; };
layout(push_constant) uniform Params { uint rows; uint cols; uint overallScaleBits; } p;
shared float sdata0[256];
shared float sdata1[256];
void main()
{
    uint r = gl_WorkGroupID.x;
    if (r >= p.rows || p.cols == 0u) return;
    uint tid = gl_LocalInvocationID.x;
    uint baseIdx = r * p.cols;
    float localTargetSum = 0.0;
    float localMass = 0.0;
    for (uint c = tid; c < p.cols; c += 256u)
    {
        float t = tprobs_buf[baseIdx + c];
        localTargetSum += t;
        localMass += abs(t);
    }
    sdata0[tid] = localTargetSum;
    sdata1[tid] = localMass;
    memoryBarrierShared();
    barrier();
    for (uint stride = 128u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride)
        {
            sdata0[tid] += sdata0[tid + stride];
            sdata1[tid] += sdata1[tid + stride];
        }
        memoryBarrierShared();
        barrier();
    }
    float targetSum = sdata0[0];
    float rowMass = sdata1[0];
    if (rowMass == 0.0)
    {
        for (uint c = tid; c < p.cols; c += 256u)
        {
            grad_logits_buf[baseIdx + c] = 0.0;
        }
    }
    else
    {
        float scale = grad_out_buf[0] * uintBitsToFloat(p.overallScaleBits);
        float rmax = rmax_buf[r];
        float shiftedLse = rlse_buf[r];
        for (uint c = tid; c < p.cols; c += 256u)
        {
            float prob = exp((logits_buf[baseIdx + c] - rmax) - shiftedLse);
            grad_logits_buf[baseIdx + c] = scale * (targetSum * prob - tprobs_buf[baseIdx + c]);
        }
    }
}
"u8);

    private static string GlslAccumFiniteFlag => s_glslAccumFiniteFlag ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float data_buf[]; };
layout(std430, set = 0, binding = 1) buffer B1 { int flag_buf[]; };
layout(push_constant) uniform Params { uint count; } p;
void main()
{
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= p.count) return;
    uint bits = floatBitsToUint(data_buf[idx]);
    if ((bits & 0x7f800000u) == 0x7f800000u)
    {
        atomicExchange(flag_buf[0], 0);
    }
}
"u8);

    private static string GlslPredicatedHaltingMask => s_glslPredicatedHaltingMask ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float scores_buf[]; };
layout(std430, set = 0, binding = 1) buffer B1 { float mask_buf[]; };
layout(push_constant) uniform Params { uint count; uint thresholdBits; } p;
void main()
{
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= p.count) return;
    float threshold = uintBitsToFloat(p.thresholdBits);
    mask_buf[idx] = (scores_buf[idx] < threshold) ? 1.0 : 0.0;
}
"u8);

    private static string GlslPredicatedTopKMask => s_glslPredicatedTopKMask ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float scores_buf[]; };
layout(std430, set = 0, binding = 1) buffer B1 { float mask_buf[]; };
layout(push_constant) uniform Params { uint rows; uint cols; uint effK; } p;
void main()
{
    uint r = gl_GlobalInvocationID.x;
    if (r >= p.rows || p.cols == 0u) return;
    uint baseIdx = r * p.cols;
    for (uint c = 0u; c < p.cols; ++c)
    {
        float sc = scores_buf[baseIdx + c];
        uint bitsC = floatBitsToUint(sc);
        bool nanC = ((bitsC & 0x7f800000u) == 0x7f800000u) && ((bitsC & 0x007fffffu) != 0u);
        uint greaterCount = 0u;
        for (uint j = 0u; j < p.cols; ++j)
        {
            float sj = scores_buf[baseIdx + j];
            uint bitsJ = floatBitsToUint(sj);
            bool nanJ = ((bitsJ & 0x7f800000u) == 0x7f800000u) && ((bitsJ & 0x007fffffu) != 0u);
            bool jBeatsC;
            if (nanJ != nanC)
            {
                jBeatsC = !nanJ;
            }
            else if (nanJ)
            {
                jBeatsC = j < c;
            }
            else
            {
                jBeatsC = (sj > sc) || ((sj == sc) && (j < c));
            }
            if (jBeatsC) ++greaterCount;
        }
        mask_buf[baseIdx + c] = (greaterCount < p.effK) ? 1.0 : 0.0;
    }
}
"u8);

    private static string GlslDeviceScalarAdamW => s_glslDeviceScalarAdamW ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) buffer B0 { float param_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float grad_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { float m_buf[]; };
layout(std430, set = 0, binding = 3) buffer B3 { float v_buf[]; };
layout(std430, set = 0, binding = 4) readonly buffer B4 { float sched_buf[]; };
layout(std430, set = 0, binding = 5) readonly buffer B5 { int flag_buf[]; };
layout(push_constant) uniform Params { uint count; uint epsBits; } p;
void main()
{
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= p.count) return;
    if (flag_buf[0] == 0) return;
    float lr = sched_buf[0];
    float wd = sched_buf[1];
    float beta1 = sched_buf[2];
    float beta2 = sched_buf[3];
    float bc1 = sched_buf[4];
    float bc2 = sched_buf[5];
    float g = grad_buf[idx];
    float pVal = param_buf[idx];
    float m = beta1 * m_buf[idx] + (1.0 - beta1) * g;
    float v = beta2 * v_buf[idx] + (1.0 - beta2) * g * g;
    m_buf[idx] = m;
    v_buf[idx] = v;
    float eps = uintBitsToFloat(p.epsBits);
    param_buf[idx] = pVal * (1.0 - lr * wd) - lr * ((m / bc1) / (sqrt(v / bc2) + eps));
}
"u8);

    private bool CanLaunchGeneratedFused(int storageBuffers, uint pushConstantBytes, long workgroupCount)
    {
        if (!IsAvailable || !IsGlslCompilerAvailable)
            return false;
        uint storageBufferLimit = Math.Min(
            _device.Limits.maxPerStageDescriptorStorageBuffers,
            _device.Limits.maxDescriptorSetStorageBuffers);
        if ((uint)storageBuffers > storageBufferLimit)
            return false;
        if (_device.Limits.maxPushConstantsSize < pushConstantBytes)
            return false;
        if (_device.Limits.maxComputeWorkGroupInvocations < (uint)GeneratedFusedWorkgroupSize ||
            _device.Limits.maxComputeWorkGroupSizeX < (uint)GeneratedFusedWorkgroupSize)
        {
            return false;
        }
        if (workgroupCount <= 0 || (ulong)workgroupCount > _device.Limits.maxComputeWorkGroupCountX)
            return false;
        return true;
    }

    private static void RequireInt32FlagBuffer(IGpuBuffer buffer, string name)
    {
        if (buffer is null)
            throw new ArgumentNullException(name);
        if (buffer.SizeInBytes < sizeof(int))
            throw new ArgumentException($"{name} must be at least {sizeof(int)} bytes.", name);
    }

    bool IFusedRowKernelBackend.TryFusedRmsNormResidual(
        IGpuBuffer input,
        IGpuBuffer residual,
        IGpuBuffer gamma,
        IGpuBuffer output,
        IGpuBuffer rmsOut,
        int rows,
        int cols,
        float epsilon)
    {
        if (rows <= 0 || cols <= 0 || (long)rows * GeneratedFusedWorkgroupSize > int.MaxValue)
            return false;
        if (!CanLaunchGeneratedFused(5, 3u * sizeof(uint), rows))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, cols, nameof(gamma));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(rmsOut, rows, nameof(rmsOut));

        GlslNaryOp(
            GlslFusedRmsNormResidual,
            new[] { input, residual, gamma, output, rmsOut },
            checked(rows * GeneratedFusedWorkgroupSize),
            new[] { (uint)rows, (uint)cols, FloatBits(epsilon) },
            GeneratedFusedWorkgroupSize);
        return true;
    }

    bool IFusedRowKernelBackend.TryFusedLayerNormResidual(
        IGpuBuffer input,
        IGpuBuffer residual,
        IGpuBuffer gamma,
        IGpuBuffer beta,
        IGpuBuffer output,
        IGpuBuffer meanOut,
        IGpuBuffer invStdOut,
        int rows,
        int cols,
        float epsilon)
    {
        if (rows <= 0 || cols <= 0 || (long)rows * GeneratedFusedWorkgroupSize > int.MaxValue)
            return false;
        if (!CanLaunchGeneratedFused(7, 3u * sizeof(uint), rows))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, cols, nameof(gamma));
        GpuBufferCapacity.Require(beta, cols, nameof(beta));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(meanOut, rows, nameof(meanOut));
        GpuBufferCapacity.Require(invStdOut, rows, nameof(invStdOut));

        GlslNaryOp(
            GlslFusedLayerNormResidual,
            new[] { input, residual, gamma, beta, output, meanOut, invStdOut },
            checked(rows * GeneratedFusedWorkgroupSize),
            new[] { (uint)rows, (uint)cols, FloatBits(epsilon) },
            GeneratedFusedWorkgroupSize);
        return true;
    }

    bool IFusedRowKernelBackend.TryFusedBiasActivationRow(
        IGpuBuffer input,
        IGpuBuffer bias,
        IGpuBuffer output,
        int rows,
        int cols,
        CompiledFusedKernels.RowActivationKind activationKind)
    {
        int actCode = activationKind switch
        {
            CompiledFusedKernels.RowActivationKind.None => 0,
            CompiledFusedKernels.RowActivationKind.ReLU => 1,
            CompiledFusedKernels.RowActivationKind.GELU => 2,
            CompiledFusedKernels.RowActivationKind.Swish => 3,
            CompiledFusedKernels.RowActivationKind.Sigmoid => 4,
            CompiledFusedKernels.RowActivationKind.Tanh => 5,
            _ => -1
        };
        if (actCode < 0)
            return false;
        return LaunchFusedBiasActivationRowCore(input, bias, output, rows, cols, actCode);
    }

    bool IBiasActivationBackend.TryBiasAddActivation(
        IGpuBuffer A,
        IGpuBuffer bias,
        IGpuBuffer C,
        int M,
        int N,
        FusedActivationType activation)
    {
        int actCode = activation switch
        {
            FusedActivationType.None => 0,
            FusedActivationType.ReLU => 1,
            FusedActivationType.GELU => 2,
            FusedActivationType.Swish => 3,
            FusedActivationType.Sigmoid => 4,
            FusedActivationType.Tanh => 5,
            _ => -1
        };
        if (actCode < 0)
            return false;
        return LaunchFusedBiasActivationRowCore(A, bias, C, M, N, actCode);
    }

    private bool LaunchFusedBiasActivationRowCore(
        IGpuBuffer input,
        IGpuBuffer bias,
        IGpuBuffer output,
        int rows,
        int cols,
        int actCode)
    {
        if (rows <= 0 || cols <= 0)
            return false;
        int total = checked(rows * cols);
        long workgroups = ((long)total + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize;
        if (!CanLaunchGeneratedFused(3, 3u * sizeof(uint), workgroups))
            return false;

        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(bias, cols, nameof(bias));
        GpuBufferCapacity.Require(output, total, nameof(output));

        GlslNaryOp(
            GlslFusedBiasActivationRow,
            new[] { input, bias, output },
            total,
            new[] { (uint)total, (uint)cols, (uint)actCode },
            GeneratedFusedWorkgroupSize);
        return true;
    }

    bool IFusedRowKernelBackend.TryFusedRotarySplitHalf(
        IGpuBuffer input,
        IGpuBuffer cos,
        IGpuBuffer sin,
        IGpuBuffer output,
        int outerCount,
        int seqLen,
        int headDim,
        int trigStride,
        bool inverseAdjoint)
    {
        if (outerCount <= 0 || seqLen <= 0 || headDim <= 0 || (headDim & 1) != 0 || trigStride < 0)
            return false;

        int rows = checked(outerCount * seqLen);
        int total = checked(rows * headDim);
        int halfDim = headDim >> 1;
        int totalPairs = checked(rows * halfDim);
        long workgroups = ((long)totalPairs + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize;
        if (!CanLaunchGeneratedFused(4, 5u * sizeof(uint), workgroups))
            return false;

        int trigRequired = checked((seqLen - 1) * trigStride + halfDim);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(cos, trigRequired, nameof(cos));
        GpuBufferCapacity.Require(sin, trigRequired, nameof(sin));
        GpuBufferCapacity.Require(output, total, nameof(output));

        float sinSign = inverseAdjoint ? -1.0f : 1.0f;
        GlslNaryOp(
            GlslFusedRotarySplitHalf,
            new[] { input, cos, sin, output },
            totalPairs,
            new[] { (uint)outerCount, (uint)seqLen, (uint)headDim, (uint)trigStride, FloatBits(sinSign) },
            GeneratedFusedWorkgroupSize);
        return true;
    }

    bool IFusedRowKernelBackend.TryFusedRmsNormResidualRope(
        IGpuBuffer input,
        IGpuBuffer residual,
        IGpuBuffer gamma,
        IGpuBuffer cos,
        IGpuBuffer sin,
        IGpuBuffer ropeOut,
        int outerCount,
        int seqLen,
        int headDim,
        int trigStride,
        float epsilon)
    {
        if (outerCount <= 0 || seqLen <= 0 || headDim <= 0 || (headDim & 1) != 0 ||
            headDim > MaxRmsNormRopeHeadDim || trigStride < 0)
        {
            return false;
        }

        int rows = checked(outerCount * seqLen);
        if ((long)rows * GeneratedFusedWorkgroupSize > int.MaxValue)
            return false;
        if (!CanLaunchGeneratedFused(6, 5u * sizeof(uint), rows))
            return false;

        int total = checked(rows * headDim);
        int halfDim = headDim >> 1;
        int trigRequired = checked((seqLen - 1) * trigStride + halfDim);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, headDim, nameof(gamma));
        GpuBufferCapacity.Require(cos, trigRequired, nameof(cos));
        GpuBufferCapacity.Require(sin, trigRequired, nameof(sin));
        GpuBufferCapacity.Require(ropeOut, total, nameof(ropeOut));

        GlslNaryOp(
            GlslFusedRmsNormResidualRope,
            new[] { input, residual, gamma, cos, sin, ropeOut },
            checked(rows * GeneratedFusedWorkgroupSize),
            new[] { (uint)rows, (uint)seqLen, (uint)headDim, (uint)trigStride, FloatBits(epsilon) },
            GeneratedFusedWorkgroupSize);
        return true;
    }

    bool IFusedRowKernelBackend.TryFusedLogSoftmaxCrossEntropyForward(
        IGpuBuffer logits,
        IGpuBuffer targetProbs,
        IGpuBuffer rowMaxOut,
        IGpuBuffer rowShiftedLseOut,
        IGpuBuffer rowLossesOut,
        IGpuBuffer rowActiveOut,
        int rows,
        int cols)
    {
        if (rows <= 0 || cols <= 0 || (long)rows * GeneratedFusedWorkgroupSize > int.MaxValue)
            return false;
        if (!CanLaunchGeneratedFused(6, 2u * sizeof(uint), rows))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(targetProbs, total, nameof(targetProbs));
        GpuBufferCapacity.Require(rowMaxOut, rows, nameof(rowMaxOut));
        GpuBufferCapacity.Require(rowShiftedLseOut, rows, nameof(rowShiftedLseOut));
        GpuBufferCapacity.Require(rowLossesOut, rows, nameof(rowLossesOut));
        GpuBufferCapacity.Require(rowActiveOut, rows, nameof(rowActiveOut));

        GlslNaryOp(
            GlslFusedLogSoftmaxCeFwd,
            new[] { logits, targetProbs, rowMaxOut, rowShiftedLseOut, rowLossesOut, rowActiveOut },
            checked(rows * GeneratedFusedWorkgroupSize),
            new[] { (uint)rows, (uint)cols },
            GeneratedFusedWorkgroupSize);
        return true;
    }

    bool IFusedRowKernelBackend.TryFusedLogSoftmaxCrossEntropyBackward(
        IGpuBuffer gradOut,
        IGpuBuffer logits,
        IGpuBuffer targetProbs,
        IGpuBuffer rowMax,
        IGpuBuffer rowShiftedLse,
        IGpuBuffer gradLogits,
        int rows,
        int cols,
        float overallScale)
    {
        if (rows <= 0 || cols <= 0 || (long)rows * GeneratedFusedWorkgroupSize > int.MaxValue)
            return false;
        if (!CanLaunchGeneratedFused(6, 3u * sizeof(uint), rows))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(gradOut, 1, nameof(gradOut));
        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(targetProbs, total, nameof(targetProbs));
        GpuBufferCapacity.Require(rowMax, rows, nameof(rowMax));
        GpuBufferCapacity.Require(rowShiftedLse, rows, nameof(rowShiftedLse));
        GpuBufferCapacity.Require(gradLogits, total, nameof(gradLogits));

        GlslNaryOp(
            GlslFusedLogSoftmaxCeBwd,
            new[] { gradOut, logits, targetProbs, rowMax, rowShiftedLse, gradLogits },
            checked(rows * GeneratedFusedWorkgroupSize),
            new[] { (uint)rows, (uint)cols, FloatBits(overallScale) },
            GeneratedFusedWorkgroupSize);
        return true;
    }

    bool IDevicePredicatedMaskBackend.TryAccumulateFiniteFlag(
        IGpuBuffer data,
        IGpuBuffer isFiniteFlagInt32,
        int count)
    {
        if (count <= 0)
            return false;
        long workgroups = ((long)count + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize;
        if (!CanLaunchGeneratedFused(2, sizeof(uint), workgroups))
            return false;

        GpuBufferCapacity.Require(data, count, nameof(data));
        RequireInt32FlagBuffer(isFiniteFlagInt32, nameof(isFiniteFlagInt32));

        GlslNaryOp(
            GlslAccumFiniteFlag,
            new[] { data, isFiniteFlagInt32 },
            count,
            new[] { (uint)count },
            GeneratedFusedWorkgroupSize);
        return true;
    }

    bool IDevicePredicatedMaskBackend.TryComputePredicatedHaltingMask(
        IGpuBuffer haltingScores,
        IGpuBuffer activeMaskOut,
        int count,
        float threshold)
    {
        if (count <= 0)
            return false;
        long workgroups = ((long)count + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize;
        if (!CanLaunchGeneratedFused(2, 2u * sizeof(uint), workgroups))
            return false;

        GpuBufferCapacity.Require(haltingScores, count, nameof(haltingScores));
        GpuBufferCapacity.Require(activeMaskOut, count, nameof(activeMaskOut));

        GlslNaryOp(
            GlslPredicatedHaltingMask,
            new[] { haltingScores, activeMaskOut },
            count,
            new[] { (uint)count, FloatBits(threshold) },
            GeneratedFusedWorkgroupSize);
        return true;
    }

    bool IDevicePredicatedMaskBackend.TryComputePredicatedTopKMask(
        IGpuBuffer scores,
        IGpuBuffer topKMaskOut,
        int rows,
        int cols,
        int k)
    {
        if (rows <= 0 || cols <= 0)
            return false;
        long workgroups = ((long)rows + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize;
        if (!CanLaunchGeneratedFused(2, 3u * sizeof(uint), workgroups))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(scores, total, nameof(scores));
        GpuBufferCapacity.Require(topKMaskOut, total, nameof(topKMaskOut));

        int effK = k < 0 ? 0 : (k > cols ? cols : k);
        GlslNaryOp(
            GlslPredicatedTopKMask,
            new[] { scores, topKMaskOut },
            rows,
            new[] { (uint)rows, (uint)cols, (uint)effK },
            GeneratedFusedWorkgroupSize);
        return true;
    }

    bool IDevicePredicatedMaskBackend.TryExecuteDeviceScalarAdamW(
        IGpuBuffer param,
        IGpuBuffer grad,
        IGpuBuffer expAvg,
        IGpuBuffer expAvgSq,
        IGpuBuffer scheduleScalars,
        IGpuBuffer isFiniteFlagInt32,
        int count,
        float epsilon)
    {
        if (count <= 0)
            return false;
        long workgroups = ((long)count + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize;
        if (!CanLaunchGeneratedFused(6, 2u * sizeof(uint), workgroups))
            return false;

        GpuBufferCapacity.Require(param, count, nameof(param));
        GpuBufferCapacity.Require(grad, count, nameof(grad));
        GpuBufferCapacity.Require(expAvg, count, nameof(expAvg));
        GpuBufferCapacity.Require(expAvgSq, count, nameof(expAvgSq));
        GpuBufferCapacity.Require(scheduleScalars, 6, nameof(scheduleScalars));
        RequireInt32FlagBuffer(isFiniteFlagInt32, nameof(isFiniteFlagInt32));

        GlslNaryOp(
            GlslDeviceScalarAdamW,
            new[] { param, grad, expAvg, expAvgSq, scheduleScalars, isFiniteFlagInt32 },
            count,
            new[] { (uint)count, FloatBits(epsilon) },
            GeneratedFusedWorkgroupSize);
        return true;
    }
}
