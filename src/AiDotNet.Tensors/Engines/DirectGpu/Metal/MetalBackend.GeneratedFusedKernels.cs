// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;
using static AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalNativeBindings;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

public sealed partial class MetalBackend
{
    private const string GeneratedFusedLibraryName = "GeneratedFusedKernels";
    private const int GeneratedFusedMaxThreads = 256;
    private const int MaxRmsNormRopeHeadDim = 2048;

    private static string? s_mslGeneratedFusedSource;

    private static string MslGeneratedFusedSource => s_mslGeneratedFusedSource ??= GeneratedKernelUtf8.Decode(@"#include <metal_stdlib>
using namespace metal;

inline float aidn_tanh_safe(float x)
{
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return -1.0f;
    return tanh(x);
}

kernel void fused_rmsnorm_residual_f32(
    device const float* x_buf [[buffer(0)]],
    device const float* res_buf [[buffer(1)]],
    device const float* gamma_buf [[buffer(2)]],
    device float* out_buf [[buffer(3)]],
    device float* rms_buf [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    if (r >= rows || cols == 0u) return;
    uint baseIdx = r * cols;
    float localSq = 0.0f;
    for (uint c = tid; c < cols; c += blockSize)
    {
        float s = x_buf[baseIdx + c] + res_buf[baseIdx + c];
        localSq += s * s;
    }
    sdata[tid] = localSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = blockSize >> 1u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rms = sqrt(sdata[0] / float(cols) + eps);
    if (tid == 0u) rms_buf[r] = rms;
    float invRms = 1.0f / rms;
    for (uint c = tid; c < cols; c += blockSize)
    {
        float s = x_buf[baseIdx + c] + res_buf[baseIdx + c];
        out_buf[baseIdx + c] = s * invRms * gamma_buf[c];
    }
}

kernel void fused_layernorm_residual_f32(
    device const float* x_buf [[buffer(0)]],
    device const float* res_buf [[buffer(1)]],
    device const float* gamma_buf [[buffer(2)]],
    device const float* beta_buf [[buffer(3)]],
    device float* out_buf [[buffer(4)]],
    device float* mean_buf [[buffer(5)]],
    device float* invstd_buf [[buffer(6)]],
    constant uint& rows [[buffer(7)]],
    constant uint& cols [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    if (r >= rows || cols == 0u) return;
    uint baseIdx = r * cols;
    float invCols = 1.0f / float(cols);
    float localSum = 0.0f;
    for (uint c = tid; c < cols; c += blockSize)
    {
        localSum += x_buf[baseIdx + c] + res_buf[baseIdx + c];
    }
    sdata[tid] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = blockSize >> 1u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = sdata[0] * invCols;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float localVar = 0.0f;
    for (uint c = tid; c < cols; c += blockSize)
    {
        float d = (x_buf[baseIdx + c] + res_buf[baseIdx + c]) - mean;
        localVar += d * d;
    }
    sdata[tid] = localVar;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = blockSize >> 1u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float invStd = 1.0f / sqrt(sdata[0] * invCols + eps);
    if (tid == 0u)
    {
        mean_buf[r] = mean;
        invstd_buf[r] = invStd;
    }
    for (uint c = tid; c < cols; c += blockSize)
    {
        float norm = ((x_buf[baseIdx + c] + res_buf[baseIdx + c]) - mean) * invStd;
        out_buf[baseIdx + c] = norm * gamma_buf[c] + beta_buf[c];
    }
}

kernel void fused_bias_activation_row_f32(
    device const float* x_buf [[buffer(0)]],
    device const float* bias_buf [[buffer(1)]],
    device float* out_buf [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& actKind [[buffer(5)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= total || cols == 0u) return;
    uint c = idx % cols;
    float z = x_buf[idx] + bias_buf[c];
    float y = z;
    if (actKind == 1u) y = fmax(z, 0.0f);
    else if (actKind == 2u) y = 0.5f * z * (1.0f + aidn_tanh_safe(0.7978845608f * (z + 0.044715f * z * z * z)));
    else if (actKind == 3u) y = z / (1.0f + exp(-z));
    else if (actKind == 4u) y = 1.0f / (1.0f + exp(-z));
    else if (actKind == 5u) y = aidn_tanh_safe(z);
    out_buf[idx] = y;
}

kernel void fused_rope_splithalf_f32(
    device const float* x_buf [[buffer(0)]],
    device const float* cos_buf [[buffer(1)]],
    device const float* sin_buf [[buffer(2)]],
    device float* out_buf [[buffer(3)]],
    constant uint& outerCount [[buffer(4)]],
    constant uint& seqLen [[buffer(5)]],
    constant uint& headDim [[buffer(6)]],
    constant uint& trigStride [[buffer(7)]],
    constant float& sinSign [[buffer(8)]],
    uint idx [[thread_position_in_grid]])
{
    uint halfDim = headDim >> 1u;
    uint totalPairs = outerCount * seqLen * halfDim;
    if (idx >= totalPairs || halfDim == 0u || seqLen == 0u) return;
    uint i = idx % halfDim;
    uint rem = idx / halfDim;
    uint s = rem % seqLen;
    uint o = rem / seqLen;
    uint baseIdx = (o * seqLen + s) * headDim;
    uint trigIdx = s * trigStride + i;
    float cv = cos_buf[trigIdx];
    float sv = sin_buf[trigIdx] * sinSign;
    float a = x_buf[baseIdx + i];
    float b = x_buf[baseIdx + halfDim + i];
    out_buf[baseIdx + i] = a * cv - b * sv;
    out_buf[baseIdx + halfDim + i] = b * cv + a * sv;
}

kernel void fused_rmsnorm_residual_rope_f32(
    device const float* x_buf [[buffer(0)]],
    device const float* res_buf [[buffer(1)]],
    device const float* gamma_buf [[buffer(2)]],
    device const float* cos_buf [[buffer(3)]],
    device const float* sin_buf [[buffer(4)]],
    device float* rope_buf [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    constant uint& seqLen [[buffer(7)]],
    constant uint& headDim [[buffer(8)]],
    constant uint& trigStride [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    threadgroup float s_norm[2048];
    if (row >= rows || headDim == 0u || headDim > 2048u || seqLen == 0u) return;
    uint baseIdx = row * headDim;
    float localSq = 0.0f;
    for (uint c = tid; c < headDim; c += blockSize)
    {
        float v = x_buf[baseIdx + c] + res_buf[baseIdx + c];
        localSq += v * v;
    }
    sdata[tid] = localSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = blockSize >> 1u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float invRms = 1.0f / sqrt(sdata[0] / float(headDim) + eps);
    for (uint c = tid; c < headDim; c += blockSize)
    {
        s_norm[c] = (x_buf[baseIdx + c] + res_buf[baseIdx + c]) * invRms * gamma_buf[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint halfDim = headDim >> 1u;
    uint s = row % seqLen;
    uint trigBase = s * trigStride;
    for (uint i = tid; i < halfDim; i += blockSize)
    {
        float a = s_norm[i];
        float b = s_norm[halfDim + i];
        float cv = cos_buf[trigBase + i];
        float sv = sin_buf[trigBase + i];
        rope_buf[baseIdx + i] = a * cv - b * sv;
        rope_buf[baseIdx + halfDim + i] = b * cv + a * sv;
    }
}

kernel void fused_logsoftmax_ce_fwd_f32(
    device const float* logits_buf [[buffer(0)]],
    device const float* tprobs_buf [[buffer(1)]],
    device float* rmax_buf [[buffer(2)]],
    device float* rlse_buf [[buffer(3)]],
    device float* rloss_buf [[buffer(4)]],
    device float* ractive_buf [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    constant uint& cols [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata0[256];
    threadgroup float sdata1[256];
    if (r >= rows || cols == 0u) return;
    uint baseIdx = r * cols;
    float localMax = logits_buf[baseIdx];
    for (uint c = tid; c < cols; c += blockSize)
    {
        localMax = fmax(localMax, logits_buf[baseIdx + c]);
    }
    sdata0[tid] = localMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = blockSize >> 1u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride) sdata0[tid] = fmax(sdata0[tid], sdata0[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rmax = sdata0[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float localExp = 0.0f;
    for (uint c = tid; c < cols; c += blockSize)
    {
        localExp += exp(logits_buf[baseIdx + c] - rmax);
    }
    sdata0[tid] = localExp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = blockSize >> 1u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride) sdata0[tid] += sdata0[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float shiftedLse = log(sdata0[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float localLoss = 0.0f;
    float localMass = 0.0f;
    for (uint c = tid; c < cols; c += blockSize)
    {
        float t = tprobs_buf[baseIdx + c];
        if (t != 0.0f)
        {
            localMass += fabs(t);
            localLoss += -t * ((logits_buf[baseIdx + c] - rmax) - shiftedLse);
        }
    }
    sdata0[tid] = localLoss;
    sdata1[tid] = localMass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = blockSize >> 1u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride)
        {
            sdata0[tid] += sdata0[tid + stride];
            sdata1[tid] += sdata1[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u)
    {
        float rowLoss = sdata0[0];
        float rowMass = sdata1[0];
        rmax_buf[r] = rmax;
        rlse_buf[r] = shiftedLse;
        rloss_buf[r] = (rowMass > 0.0f) ? rowLoss : 0.0f;
        ractive_buf[r] = (rowMass > 0.0f) ? 1.0f : 0.0f;
    }
}

kernel void fused_logsoftmax_ce_bwd_f32(
    device const float* grad_out_buf [[buffer(0)]],
    device const float* logits_buf [[buffer(1)]],
    device const float* tprobs_buf [[buffer(2)]],
    device const float* rmax_buf [[buffer(3)]],
    device const float* rlse_buf [[buffer(4)]],
    device float* grad_logits_buf [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    constant uint& cols [[buffer(7)]],
    constant float& overallScale [[buffer(8)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata0[256];
    threadgroup float sdata1[256];
    if (r >= rows || cols == 0u) return;
    uint baseIdx = r * cols;
    float localTargetSum = 0.0f;
    float localMass = 0.0f;
    for (uint c = tid; c < cols; c += blockSize)
    {
        float t = tprobs_buf[baseIdx + c];
        localTargetSum += t;
        localMass += fabs(t);
    }
    sdata0[tid] = localTargetSum;
    sdata1[tid] = localMass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = blockSize >> 1u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride)
        {
            sdata0[tid] += sdata0[tid + stride];
            sdata1[tid] += sdata1[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float targetSum = sdata0[0];
    float rowMass = sdata1[0];
    if (rowMass == 0.0f)
    {
        for (uint c = tid; c < cols; c += blockSize)
        {
            grad_logits_buf[baseIdx + c] = 0.0f;
        }
    }
    else
    {
        float scale = grad_out_buf[0] * overallScale;
        float rmax = rmax_buf[r];
        float shiftedLse = rlse_buf[r];
        for (uint c = tid; c < cols; c += blockSize)
        {
            float prob = exp((logits_buf[baseIdx + c] - rmax) - shiftedLse);
            grad_logits_buf[baseIdx + c] = scale * (targetSum * prob - tprobs_buf[baseIdx + c]);
        }
    }
}

kernel void accum_finite_flag_f32(
    device const float* data_buf [[buffer(0)]],
    device atomic_int* flag_buf [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= count) return;
    uint bits = as_type<uint>(data_buf[idx]);
    if ((bits & 0x7f800000u) == 0x7f800000u)
    {
        atomic_store_explicit(&flag_buf[0], 0, memory_order_relaxed);
    }
}

kernel void device_predicated_halting_mask_f32(
    device const float* scores_buf [[buffer(0)]],
    device float* mask_buf [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    constant float& threshold [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= count) return;
    mask_buf[idx] = (scores_buf[idx] < threshold) ? 1.0f : 0.0f;
}

kernel void device_predicated_topk_mask_f32(
    device const float* scores_buf [[buffer(0)]],
    device float* mask_buf [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    constant uint& effK [[buffer(4)]],
    uint r [[thread_position_in_grid]])
{
    if (r >= rows || cols == 0u) return;
    uint baseIdx = r * cols;
    for (uint c = 0u; c < cols; ++c)
    {
        float sc = scores_buf[baseIdx + c];
        uint bitsC = as_type<uint>(sc);
        bool nanC = ((bitsC & 0x7f800000u) == 0x7f800000u) && ((bitsC & 0x007fffffu) != 0u);
        uint greaterCount = 0u;
        for (uint j = 0u; j < cols; ++j)
        {
            float sj = scores_buf[baseIdx + j];
            uint bitsJ = as_type<uint>(sj);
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
        mask_buf[baseIdx + c] = (greaterCount < effK) ? 1.0f : 0.0f;
    }
}

kernel void device_scalar_adamw_update_f32(
    device float* param_buf [[buffer(0)]],
    device const float* grad_buf [[buffer(1)]],
    device float* m_buf [[buffer(2)]],
    device float* v_buf [[buffer(3)]],
    device const float* sched_buf [[buffer(4)]],
    device const int* flag_buf [[buffer(5)]],
    constant uint& count [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= count) return;
    if (flag_buf[0] == 0) return;
    float lr = sched_buf[0];
    float wd = sched_buf[1];
    float beta1 = sched_buf[2];
    float beta2 = sched_buf[3];
    float bc1 = sched_buf[4];
    float bc2 = sched_buf[5];
    float g = grad_buf[idx];
    float pVal = param_buf[idx];
    float m = beta1 * m_buf[idx] + (1.0f - beta1) * g;
    float v = beta2 * v_buf[idx] + (1.0f - beta2) * g * g;
    m_buf[idx] = m;
    v_buf[idx] = v;
    param_buf[idx] = pVal * (1.0f - lr * wd) - lr * ((m / bc1) / (sqrt(v / bc2) + eps));
}
"u8);

    private MetalPipelineState GetGeneratedFusedPipeline(string kernelName)
    {
        MetalPipelineState pipeline = _shaderLibrary.GetOrCreatePipelineState(
            GeneratedFusedLibraryName, MslGeneratedFusedSource, kernelName);
        GpuKernelDiagnostics.RegisterKernelName(pipeline.Handle, kernelName);
        return pipeline;
    }

    private static bool TrySelectRowReductionGroupSize(MetalPipelineState pipeline, out int groupSize)
    {
        int maxThreads = Math.Min(GeneratedFusedMaxThreads, pipeline.MaxTotalThreadsPerThreadgroup);
        if (maxThreads < 1)
        {
            groupSize = 0;
            return false;
        }
        int p2 = 1;
        while (p2 * 2 <= maxThreads)
            p2 *= 2;
        groupSize = p2;
        return true;
    }

    private MetalGpuBuffer AsMetalGeneratedBuffer(IGpuBuffer buffer, string parameterName)
    {
        if (buffer is not MetalGpuBuffer metalBuffer ||
            !ReferenceEquals(metalBuffer.OwningDevice, _device))
        {
            throw new ArgumentException("Every buffer must belong to this Metal backend.", parameterName);
        }
        return metalBuffer;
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
        if (!IsAvailable || rows <= 0 || cols <= 0)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, cols, nameof(gamma));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(rmsOut, rows, nameof(rmsOut));

        var mbInput = AsMetalGeneratedBuffer(input, nameof(input));
        var mbResidual = AsMetalGeneratedBuffer(residual, nameof(residual));
        var mbGamma = AsMetalGeneratedBuffer(gamma, nameof(gamma));
        var mbOutput = AsMetalGeneratedBuffer(output, nameof(output));
        var mbRmsOut = AsMetalGeneratedBuffer(rmsOut, nameof(rmsOut));

        var pipeline = GetGeneratedFusedPipeline("fused_rmsnorm_residual_f32");
        if (!TrySelectRowReductionGroupSize(pipeline, out int groupSize))
            return false;

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(mbInput, 0);
        encoder.SetBuffer(mbResidual, 1);
        encoder.SetBuffer(mbGamma, 2);
        encoder.SetBuffer(mbOutput, 3);
        encoder.SetBuffer(mbRmsOut, 4);
        encoder.SetBytes((uint)rows, 5);
        encoder.SetBytes((uint)cols, 6);
        encoder.SetBytes(epsilon, 7);
        encoder.DispatchThreadgroups(new MTLSize((ulong)rows, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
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
        if (!IsAvailable || rows <= 0 || cols <= 0)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, cols, nameof(gamma));
        GpuBufferCapacity.Require(beta, cols, nameof(beta));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(meanOut, rows, nameof(meanOut));
        GpuBufferCapacity.Require(invStdOut, rows, nameof(invStdOut));

        var mbInput = AsMetalGeneratedBuffer(input, nameof(input));
        var mbResidual = AsMetalGeneratedBuffer(residual, nameof(residual));
        var mbGamma = AsMetalGeneratedBuffer(gamma, nameof(gamma));
        var mbBeta = AsMetalGeneratedBuffer(beta, nameof(beta));
        var mbOutput = AsMetalGeneratedBuffer(output, nameof(output));
        var mbMeanOut = AsMetalGeneratedBuffer(meanOut, nameof(meanOut));
        var mbInvStdOut = AsMetalGeneratedBuffer(invStdOut, nameof(invStdOut));

        var pipeline = GetGeneratedFusedPipeline("fused_layernorm_residual_f32");
        if (!TrySelectRowReductionGroupSize(pipeline, out int groupSize))
            return false;

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(mbInput, 0);
        encoder.SetBuffer(mbResidual, 1);
        encoder.SetBuffer(mbGamma, 2);
        encoder.SetBuffer(mbBeta, 3);
        encoder.SetBuffer(mbOutput, 4);
        encoder.SetBuffer(mbMeanOut, 5);
        encoder.SetBuffer(mbInvStdOut, 6);
        encoder.SetBytes((uint)rows, 7);
        encoder.SetBytes((uint)cols, 8);
        encoder.SetBytes(epsilon, 9);
        encoder.DispatchThreadgroups(new MTLSize((ulong)rows, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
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
        if (!IsAvailable || rows <= 0 || cols <= 0)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(bias, cols, nameof(bias));
        GpuBufferCapacity.Require(output, total, nameof(output));

        var mbInput = AsMetalGeneratedBuffer(input, nameof(input));
        var mbBias = AsMetalGeneratedBuffer(bias, nameof(bias));
        var mbOutput = AsMetalGeneratedBuffer(output, nameof(output));

        var pipeline = GetGeneratedFusedPipeline("fused_bias_activation_row_f32");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(total);
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(mbInput, 0);
        encoder.SetBuffer(mbBias, 1);
        encoder.SetBuffer(mbOutput, 2);
        encoder.SetBytes((uint)total, 3);
        encoder.SetBytes((uint)cols, 4);
        encoder.SetBytes((uint)actCode, 5);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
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
        if (!IsAvailable || outerCount <= 0 || seqLen <= 0 || headDim <= 0 || (headDim & 1) != 0 || trigStride < 0)
            return false;

        int rows = checked(outerCount * seqLen);
        int total = checked(rows * headDim);
        int halfDim = headDim >> 1;
        int totalPairs = checked(rows * halfDim);
        int trigRequired = checked((seqLen - 1) * trigStride + halfDim);

        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(cos, trigRequired, nameof(cos));
        GpuBufferCapacity.Require(sin, trigRequired, nameof(sin));
        GpuBufferCapacity.Require(output, total, nameof(output));

        var mbInput = AsMetalGeneratedBuffer(input, nameof(input));
        var mbCos = AsMetalGeneratedBuffer(cos, nameof(cos));
        var mbSin = AsMetalGeneratedBuffer(sin, nameof(sin));
        var mbOutput = AsMetalGeneratedBuffer(output, nameof(output));

        float sinSign = inverseAdjoint ? -1.0f : 1.0f;
        var pipeline = GetGeneratedFusedPipeline("fused_rope_splithalf_f32");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(totalPairs);
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(mbInput, 0);
        encoder.SetBuffer(mbCos, 1);
        encoder.SetBuffer(mbSin, 2);
        encoder.SetBuffer(mbOutput, 3);
        encoder.SetBytes((uint)outerCount, 4);
        encoder.SetBytes((uint)seqLen, 5);
        encoder.SetBytes((uint)headDim, 6);
        encoder.SetBytes((uint)trigStride, 7);
        encoder.SetBytes(sinSign, 8);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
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
        if (!IsAvailable || outerCount <= 0 || seqLen <= 0 || headDim <= 0 || (headDim & 1) != 0 ||
            headDim > MaxRmsNormRopeHeadDim || trigStride < 0)
        {
            return false;
        }

        int rows = checked(outerCount * seqLen);
        int total = checked(rows * headDim);
        int halfDim = headDim >> 1;
        int trigRequired = checked((seqLen - 1) * trigStride + halfDim);

        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, headDim, nameof(gamma));
        GpuBufferCapacity.Require(cos, trigRequired, nameof(cos));
        GpuBufferCapacity.Require(sin, trigRequired, nameof(sin));
        GpuBufferCapacity.Require(ropeOut, total, nameof(ropeOut));

        var mbInput = AsMetalGeneratedBuffer(input, nameof(input));
        var mbResidual = AsMetalGeneratedBuffer(residual, nameof(residual));
        var mbGamma = AsMetalGeneratedBuffer(gamma, nameof(gamma));
        var mbCos = AsMetalGeneratedBuffer(cos, nameof(cos));
        var mbSin = AsMetalGeneratedBuffer(sin, nameof(sin));
        var mbRopeOut = AsMetalGeneratedBuffer(ropeOut, nameof(ropeOut));

        var pipeline = GetGeneratedFusedPipeline("fused_rmsnorm_residual_rope_f32");
        if (!TrySelectRowReductionGroupSize(pipeline, out int groupSize))
            return false;

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(mbInput, 0);
        encoder.SetBuffer(mbResidual, 1);
        encoder.SetBuffer(mbGamma, 2);
        encoder.SetBuffer(mbCos, 3);
        encoder.SetBuffer(mbSin, 4);
        encoder.SetBuffer(mbRopeOut, 5);
        encoder.SetBytes((uint)rows, 6);
        encoder.SetBytes((uint)seqLen, 7);
        encoder.SetBytes((uint)headDim, 8);
        encoder.SetBytes((uint)trigStride, 9);
        encoder.SetBytes(epsilon, 10);
        encoder.DispatchThreadgroups(new MTLSize((ulong)rows, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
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
        if (!IsAvailable || rows <= 0 || cols <= 0)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(targetProbs, total, nameof(targetProbs));
        GpuBufferCapacity.Require(rowMaxOut, rows, nameof(rowMaxOut));
        GpuBufferCapacity.Require(rowShiftedLseOut, rows, nameof(rowShiftedLseOut));
        GpuBufferCapacity.Require(rowLossesOut, rows, nameof(rowLossesOut));
        GpuBufferCapacity.Require(rowActiveOut, rows, nameof(rowActiveOut));

        var mbLogits = AsMetalGeneratedBuffer(logits, nameof(logits));
        var mbTargetProbs = AsMetalGeneratedBuffer(targetProbs, nameof(targetProbs));
        var mbRowMaxOut = AsMetalGeneratedBuffer(rowMaxOut, nameof(rowMaxOut));
        var mbRowShiftedLseOut = AsMetalGeneratedBuffer(rowShiftedLseOut, nameof(rowShiftedLseOut));
        var mbRowLossesOut = AsMetalGeneratedBuffer(rowLossesOut, nameof(rowLossesOut));
        var mbRowActiveOut = AsMetalGeneratedBuffer(rowActiveOut, nameof(rowActiveOut));

        var pipeline = GetGeneratedFusedPipeline("fused_logsoftmax_ce_fwd_f32");
        if (!TrySelectRowReductionGroupSize(pipeline, out int groupSize))
            return false;

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(mbLogits, 0);
        encoder.SetBuffer(mbTargetProbs, 1);
        encoder.SetBuffer(mbRowMaxOut, 2);
        encoder.SetBuffer(mbRowShiftedLseOut, 3);
        encoder.SetBuffer(mbRowLossesOut, 4);
        encoder.SetBuffer(mbRowActiveOut, 5);
        encoder.SetBytes((uint)rows, 6);
        encoder.SetBytes((uint)cols, 7);
        encoder.DispatchThreadgroups(new MTLSize((ulong)rows, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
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
        if (!IsAvailable || rows <= 0 || cols <= 0)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(gradOut, 1, nameof(gradOut));
        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(targetProbs, total, nameof(targetProbs));
        GpuBufferCapacity.Require(rowMax, rows, nameof(rowMax));
        GpuBufferCapacity.Require(rowShiftedLse, rows, nameof(rowShiftedLse));
        GpuBufferCapacity.Require(gradLogits, total, nameof(gradLogits));

        var mbGradOut = AsMetalGeneratedBuffer(gradOut, nameof(gradOut));
        var mbLogits = AsMetalGeneratedBuffer(logits, nameof(logits));
        var mbTargetProbs = AsMetalGeneratedBuffer(targetProbs, nameof(targetProbs));
        var mbRowMax = AsMetalGeneratedBuffer(rowMax, nameof(rowMax));
        var mbRowShiftedLse = AsMetalGeneratedBuffer(rowShiftedLse, nameof(rowShiftedLse));
        var mbGradLogits = AsMetalGeneratedBuffer(gradLogits, nameof(gradLogits));

        var pipeline = GetGeneratedFusedPipeline("fused_logsoftmax_ce_bwd_f32");
        if (!TrySelectRowReductionGroupSize(pipeline, out int groupSize))
            return false;

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(mbGradOut, 0);
        encoder.SetBuffer(mbLogits, 1);
        encoder.SetBuffer(mbTargetProbs, 2);
        encoder.SetBuffer(mbRowMax, 3);
        encoder.SetBuffer(mbRowShiftedLse, 4);
        encoder.SetBuffer(mbGradLogits, 5);
        encoder.SetBytes((uint)rows, 6);
        encoder.SetBytes((uint)cols, 7);
        encoder.SetBytes(overallScale, 8);
        encoder.DispatchThreadgroups(new MTLSize((ulong)rows, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
        return true;
    }

    bool IDevicePredicatedMaskBackend.TryAccumulateFiniteFlag(
        IGpuBuffer data,
        IGpuBuffer isFiniteFlagInt32,
        int count)
    {
        if (!IsAvailable || count <= 0)
            return false;

        GpuBufferCapacity.Require(data, count, nameof(data));
        RequireInt32FlagBuffer(isFiniteFlagInt32, nameof(isFiniteFlagInt32));

        var mbData = AsMetalGeneratedBuffer(data, nameof(data));
        var mbFlag = AsMetalGeneratedBuffer(isFiniteFlagInt32, nameof(isFiniteFlagInt32));

        var pipeline = GetGeneratedFusedPipeline("accum_finite_flag_f32");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(count);
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(mbData, 0);
        encoder.SetBuffer(mbFlag, 1);
        encoder.SetBytes((uint)count, 2);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
        return true;
    }

    bool IDevicePredicatedMaskBackend.TryComputePredicatedHaltingMask(
        IGpuBuffer haltingScores,
        IGpuBuffer activeMaskOut,
        int count,
        float threshold)
    {
        if (!IsAvailable || count <= 0)
            return false;

        GpuBufferCapacity.Require(haltingScores, count, nameof(haltingScores));
        GpuBufferCapacity.Require(activeMaskOut, count, nameof(activeMaskOut));

        var mbScores = AsMetalGeneratedBuffer(haltingScores, nameof(haltingScores));
        var mbMask = AsMetalGeneratedBuffer(activeMaskOut, nameof(activeMaskOut));

        var pipeline = GetGeneratedFusedPipeline("device_predicated_halting_mask_f32");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(count);
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(mbScores, 0);
        encoder.SetBuffer(mbMask, 1);
        encoder.SetBytes((uint)count, 2);
        encoder.SetBytes(threshold, 3);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
        return true;
    }

    bool IDevicePredicatedMaskBackend.TryComputePredicatedTopKMask(
        IGpuBuffer scores,
        IGpuBuffer topKMaskOut,
        int rows,
        int cols,
        int k)
    {
        if (!IsAvailable || rows <= 0 || cols <= 0)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(scores, total, nameof(scores));
        GpuBufferCapacity.Require(topKMaskOut, total, nameof(topKMaskOut));

        var mbScores = AsMetalGeneratedBuffer(scores, nameof(scores));
        var mbMask = AsMetalGeneratedBuffer(topKMaskOut, nameof(topKMaskOut));

        int effK = k < 0 ? 0 : (k > cols ? cols : k);
        var pipeline = GetGeneratedFusedPipeline("device_predicated_topk_mask_f32");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(rows);
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(mbScores, 0);
        encoder.SetBuffer(mbMask, 1);
        encoder.SetBytes((uint)rows, 2);
        encoder.SetBytes((uint)cols, 3);
        encoder.SetBytes((uint)effK, 4);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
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
        if (!IsAvailable || count <= 0)
            return false;

        GpuBufferCapacity.Require(param, count, nameof(param));
        GpuBufferCapacity.Require(grad, count, nameof(grad));
        GpuBufferCapacity.Require(expAvg, count, nameof(expAvg));
        GpuBufferCapacity.Require(expAvgSq, count, nameof(expAvgSq));
        GpuBufferCapacity.Require(scheduleScalars, 6, nameof(scheduleScalars));
        RequireInt32FlagBuffer(isFiniteFlagInt32, nameof(isFiniteFlagInt32));

        var mbParam = AsMetalGeneratedBuffer(param, nameof(param));
        var mbGrad = AsMetalGeneratedBuffer(grad, nameof(grad));
        var mbExpAvg = AsMetalGeneratedBuffer(expAvg, nameof(expAvg));
        var mbExpAvgSq = AsMetalGeneratedBuffer(expAvgSq, nameof(expAvgSq));
        var mbSched = AsMetalGeneratedBuffer(scheduleScalars, nameof(scheduleScalars));
        var mbFlag = AsMetalGeneratedBuffer(isFiniteFlagInt32, nameof(isFiniteFlagInt32));

        var pipeline = GetGeneratedFusedPipeline("device_scalar_adamw_update_f32");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(count);
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(mbParam, 0);
        encoder.SetBuffer(mbGrad, 1);
        encoder.SetBuffer(mbExpAvg, 2);
        encoder.SetBuffer(mbExpAvgSq, 3);
        encoder.SetBuffer(mbSched, 4);
        encoder.SetBuffer(mbFlag, 5);
        encoder.SetBytes((uint)count, 6);
        encoder.SetBytes(epsilon, 7);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
        return true;
    }
}
