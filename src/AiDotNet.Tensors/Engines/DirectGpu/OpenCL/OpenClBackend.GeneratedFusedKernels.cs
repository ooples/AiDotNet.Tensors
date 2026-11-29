// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

public sealed partial class OpenClBackend : IFusedRowKernelBackend, IDevicePredicatedMaskBackend, IBiasActivationBackend
{
    private static string? s_lazyGeneratedFusedOpenClSource;

    private static string GeneratedFusedOpenClSource => s_lazyGeneratedFusedOpenClSource ??= GeneratedKernelUtf8.Decode(@"
#define AIDN_ROW_ACT_NONE 0
#define AIDN_ROW_ACT_RELU 1
#define AIDN_ROW_ACT_GELU 2
#define AIDN_ROW_ACT_SWISH 3
#define AIDN_ROW_ACT_SIGMOID 4
#define AIDN_ROW_ACT_TANH 5

inline int aidn_is_nan_f32(float v) {
    uint bits = as_uint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

inline float aidn_max_f32(float a, float b) {
    if (aidn_is_nan_f32(a)) return a;
    if (aidn_is_nan_f32(b)) return b;
    return (b > a) ? b : a;
}

inline float aidn_wg_reduce_sum(float val, __local float* sdata, int tid, int blockSize) {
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

inline float aidn_wg_reduce_max(float val, __local float* sdata, int tid, int blockSize) {
    sdata[tid] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = blockSize >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] = aidn_max_f32(sdata[tid], sdata[tid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float res = sdata[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return res;
}

__kernel void fused_rmsnorm_residual_f32(
    __global const float* x,
    __global const float* residual,
    __global const float* gamma,
    __global float* output,
    __global float* rms_out,
    const int rows,
    const int cols,
    const float eps)
{
    __local float sdata[256];
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        float localSq = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float s = x[baseIdx + c] + residual[baseIdx + c];
            localSq += s * s;
        }
        float totalSq = aidn_wg_reduce_sum(localSq, sdata, tid, blockSize);
        float rms = sqrt(totalSq / (float)cols + eps);
        if (tid == 0) {
            rms_out[row] = rms;
        }
        float invRms = 1.0f / rms;
        for (int c = tid; c < cols; c += blockSize) {
            float s = x[baseIdx + c] + residual[baseIdx + c];
            output[baseIdx + c] = s * invRms * gamma[c];
        }
    }
}

__kernel void fused_layernorm_residual_f32(
    __global const float* x,
    __global const float* residual,
    __global const float* gamma,
    __global const float* beta,
    __global float* output,
    __global float* mean_out,
    __global float* invstd_out,
    const int rows,
    const int cols,
    const float eps)
{
    __local float sdata[256];
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        float localSum = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            localSum += x[baseIdx + c] + residual[baseIdx + c];
        }
        float mean = aidn_wg_reduce_sum(localSum, sdata, tid, blockSize) / (float)cols;
        float localVar = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float d = (x[baseIdx + c] + residual[baseIdx + c]) - mean;
            localVar += d * d;
        }
        float varVal = aidn_wg_reduce_sum(localVar, sdata, tid, blockSize) / (float)cols;
        float invStd = 1.0f / sqrt(varVal + eps);
        if (tid == 0) {
            mean_out[row] = mean;
            invstd_out[row] = invStd;
        }
        for (int c = tid; c < cols; c += blockSize) {
            float norm = ((x[baseIdx + c] + residual[baseIdx + c]) - mean) * invStd;
            output[baseIdx + c] = norm * gamma[c] + beta[c];
        }
    }
}

__kernel void fused_bias_activation_row_f32(
    __global const float* x,
    __global const float* bias,
    __global float* output,
    const int rows,
    const int cols,
    const int act_kind)
{
    int total = rows * cols;
    int tid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int idx = tid; idx < total; idx += stride) {
        int c = idx % cols;
        float z = x[idx] + bias[c];
        float y = z;
        if (act_kind == AIDN_ROW_ACT_RELU) {
            y = (z > 0.0f) ? z : 0.0f;
        } else if (act_kind == AIDN_ROW_ACT_GELU) {
            y = 0.5f * z * (1.0f + tanh(0.7978845608f * (z + 0.044715f * z * z * z)));
        } else if (act_kind == AIDN_ROW_ACT_SWISH) {
            y = z / (1.0f + exp(-z));
        } else if (act_kind == AIDN_ROW_ACT_SIGMOID) {
            y = 1.0f / (1.0f + exp(-z));
        } else if (act_kind == AIDN_ROW_ACT_TANH) {
            y = tanh(z);
        }
        output[idx] = y;
    }
}

__kernel void fused_rope_splithalf_f32(
    __global const float* x,
    __global const float* cos_tab,
    __global const float* sin_tab,
    __global float* output,
    const int outer_count,
    const int seq_len,
    const int head_dim,
    const int trig_stride,
    const float sin_sign)
{
    int halfDim = head_dim >> 1;
    int totalPairs = outer_count * seq_len * halfDim;
    int tid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int idx = tid; idx < totalPairs; idx += stride) {
        int i = idx % halfDim;
        int rem = idx / halfDim;
        int s = rem % seq_len;
        int o = rem / seq_len;
        int baseIdx = (o * seq_len + s) * head_dim;
        int trigIdx = s * trig_stride + i;
        float cv = cos_tab[trigIdx];
        float sv = sin_tab[trigIdx] * sin_sign;
        float a = x[baseIdx + i];
        float b = x[baseIdx + halfDim + i];
        output[baseIdx + i] = a * cv - b * sv;
        output[baseIdx + halfDim + i] = b * cv + a * sv;
    }
}

__kernel void fused_rmsnorm_residual_rope_f32(
    __global const float* x,
    __global const float* residual,
    __global const float* gamma,
    __global const float* cos_tab,
    __global const float* sin_tab,
    __global float* rope_out,
    const int outer_count,
    const int seq_len,
    const int head_dim,
    const int trig_stride,
    const float eps,
    __local float* s_norm)
{
    __local float sdata[256];
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    int totalRows = outer_count * seq_len;
    int halfDim = head_dim >> 1;
    for (int row = (int)get_group_id(0); row < totalRows; row += numGroups) {
        int s = row % seq_len;
        int baseIdx = row * head_dim;
        float localSq = 0.0f;
        for (int c = tid; c < head_dim; c += blockSize) {
            float u = x[baseIdx + c] + residual[baseIdx + c];
            localSq += u * u;
        }
        float sumSq = aidn_wg_reduce_sum(localSq, sdata, tid, blockSize);
        float invRms = 1.0f / sqrt(sumSq / (float)head_dim + eps);
        for (int c = tid; c < head_dim; c += blockSize) {
            float u = x[baseIdx + c] + residual[baseIdx + c];
            s_norm[c] = u * invRms * gamma[c];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = tid; i < halfDim; i += blockSize) {
            float a = s_norm[i];
            float b = s_norm[i + halfDim];
            int trigIdx = s * trig_stride + i;
            float cv = cos_tab[trigIdx];
            float sv = sin_tab[trigIdx];
            rope_out[baseIdx + i] = a * cv - b * sv;
            rope_out[baseIdx + halfDim + i] = b * cv + a * sv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void fused_logsoftmax_ce_fwd_f32(
    __global const float* logits,
    __global const float* target_probs,
    __global float* row_max_out,
    __global float* row_shifted_lse_out,
    __global float* row_losses_out,
    __global float* row_active_out,
    const int rows,
    const int cols)
{
    __local float sdata[256];
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float negInf = as_float(0xff800000u);
    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        float localMax = negInf;
        for (int c = tid; c < cols; c += blockSize) {
            localMax = aidn_max_f32(localMax, logits[baseIdx + c]);
        }
        float rmax = aidn_wg_reduce_max(localMax, sdata, tid, blockSize);
        float localExp = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            localExp += exp(logits[baseIdx + c] - rmax);
        }
        float shiftedLse = log(aidn_wg_reduce_sum(localExp, sdata, tid, blockSize));
        float localMass = 0.0f;
        float localLoss = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float t = target_probs[baseIdx + c];
            if (t != 0.0f) {
                localMass += fabs(t);
                localLoss -= t * ((logits[baseIdx + c] - rmax) - shiftedLse);
            }
        }
        float rowMass = aidn_wg_reduce_sum(localMass, sdata, tid, blockSize);
        float rowLoss = aidn_wg_reduce_sum(localLoss, sdata, tid, blockSize);
        if (tid == 0) {
            row_max_out[row] = rmax;
            row_shifted_lse_out[row] = shiftedLse;
            row_losses_out[row] = (rowMass > 0.0f) ? rowLoss : 0.0f;
            row_active_out[row] = (rowMass > 0.0f) ? 1.0f : 0.0f;
        }
    }
}

__kernel void fused_logsoftmax_ce_bwd_f32(
    __global const float* grad_out,
    __global const float* logits,
    __global const float* target_probs,
    __global const float* row_max,
    __global const float* row_shifted_lse,
    __global float* grad_logits,
    const int rows,
    const int cols,
    const float overall_scale)
{
    __local float sdata[256];
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float scale = grad_out[0] * overall_scale;
    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        float localTargetSum = 0.0f;
        float localMass = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float t = target_probs[baseIdx + c];
            localTargetSum += t;
            localMass += fabs(t);
        }
        float targetSum = aidn_wg_reduce_sum(localTargetSum, sdata, tid, blockSize);
        float rowMass = aidn_wg_reduce_sum(localMass, sdata, tid, blockSize);
        if (rowMass == 0.0f) {
            for (int c = tid; c < cols; c += blockSize) {
                grad_logits[baseIdx + c] = 0.0f;
            }
        } else {
            float rmax = row_max[row];
            float shiftedLse = row_shifted_lse[row];
            for (int c = tid; c < cols; c += blockSize) {
                float prob = exp((logits[baseIdx + c] - rmax) - shiftedLse);
                grad_logits[baseIdx + c] = scale * (targetSum * prob - target_probs[baseIdx + c]);
            }
        }
    }
}

__kernel void accum_finite_flag_f32(
    __global const float* data,
    __global int* is_finite_flag,
    const int n)
{
    int tid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    int localBad = 0;
    for (int i = tid; i < n; i += stride) {
        uint bits = as_uint(data[i]);
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            localBad = 1;
            break;
        }
    }
    if (localBad != 0) {
        atomic_xchg((volatile __global int*)is_finite_flag, 0);
    }
}

__kernel void device_predicated_halting_mask_f32(
    __global const float* halting_scores,
    __global float* active_mask_out,
    const int n,
    const float threshold)
{
    int tid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int i = tid; i < n; i += stride) {
        active_mask_out[i] = (halting_scores[i] < threshold) ? 1.0f : 0.0f;
    }
}

__kernel void device_predicated_topk_mask_f32(
    __global const float* scores,
    __global float* topk_mask_out,
    const int rows,
    const int cols,
    const int k)
{
    int tid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    int effK = (k <= 0) ? 0 : ((k < cols) ? k : cols);
    for (int row = tid; row < rows; row += stride) {
        int baseIdx = row * cols;
        for (int c = 0; c < cols; c++) {
            float sc = scores[baseIdx + c];
            uint bitsC = as_uint(sc);
            int nanC = ((bitsC & 0x7f800000u) == 0x7f800000u) && ((bitsC & 0x007fffffu) != 0u);
            int greaterCount = 0;
            for (int j = 0; j < cols; j++) {
                float sj = scores[baseIdx + j];
                uint bitsJ = as_uint(sj);
                int nanJ = ((bitsJ & 0x7f800000u) == 0x7f800000u) && ((bitsJ & 0x007fffffu) != 0u);
                int jBeatsC = (nanJ != nanC)
                    ? (nanJ == 0 ? 1 : 0)
                    : (nanJ != 0 ? (j < c ? 1 : 0) : ((sj > sc || (sj == sc && j < c)) ? 1 : 0));
                if (jBeatsC != 0) {
                    greaterCount++;
                }
            }
            topk_mask_out[baseIdx + c] = (greaterCount < effK) ? 1.0f : 0.0f;
        }
    }
}

__kernel void device_scalar_adamw_update_f32(
    __global float* param,
    __global const float* grad,
    __global float* exp_avg,
    __global float* exp_avg_sq,
    __global const float* schedule_scalars,
    __global const int* is_finite_flag,
    const int n,
    const float eps)
{
    if (is_finite_flag[0] == 0) return;
    float lr = schedule_scalars[0];
    float wd = schedule_scalars[1];
    float beta1 = schedule_scalars[2];
    float beta2 = schedule_scalars[3];
    float bc1 = schedule_scalars[4];
    float bc2 = schedule_scalars[5];

    int tid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int i = tid; i < n; i += stride) {
        float g = grad[i];
        float p = param[i];
        float m = beta1 * exp_avg[i] + (1.0f - beta1) * g;
        float v = beta2 * exp_avg_sq[i] + (1.0f - beta2) * g * g;
        exp_avg[i] = m;
        exp_avg_sq[i] = v;
        param[i] = p * (1.0f - lr * wd) - lr * ((m / bc1) / (sqrt(v / bc2) + eps));
    }
}
"u8);

    private object? _generatedFusedLock;
    private CompiledOpenClGeneratedFusedModule? _generatedFusedModule;
    private bool _generatedFusedCompileFailed;

    private object EnsureGeneratedFusedLock()
    {
        object? existing = Volatile.Read(ref _generatedFusedLock);
        if (existing is not null)
            return existing;
        var created = new object();
        return Interlocked.CompareExchange(ref _generatedFusedLock, created, null) ?? created;
    }

    private CompiledOpenClGeneratedFusedModule? EnsureGeneratedFusedKernelsLoaded(out DirectOpenClContext? activeContext)
    {
        activeContext = _context;
        if (_disposed || !IsAvailable || activeContext is null)
            return null;

        CompiledOpenClGeneratedFusedModule? existing = Volatile.Read(ref _generatedFusedModule);
        if (existing is not null)
            return existing;
        if (Volatile.Read(ref _generatedFusedCompileFailed))
            return null;

        lock (EnsureGeneratedFusedLock())
        {
            activeContext = _context;
            if (_disposed || !IsAvailable || activeContext is null || _generatedFusedCompileFailed)
                return null;
            if (_generatedFusedModule is not null)
                return _generatedFusedModule;

            try
            {
                CompiledOpenClGeneratedFusedModule compiled = CompileGeneratedFusedOpenClModule(activeContext);
                Volatile.Write(ref _generatedFusedModule, compiled);
                return compiled;
            }
            catch (Exception ex)
            {
                _generatedFusedCompileFailed = true;
                System.Diagnostics.Trace.TraceWarning(
                    $"OpenCL generated fused kernels failed to compile: {ex.Message}");
                return null;
            }
        }
    }

    private static CompiledOpenClGeneratedFusedModule CompileGeneratedFusedOpenClModule(DirectOpenClContext context)
    {
        string source = GeneratedFusedOpenClSource;
        // Build with StrictMathFlags (no -cl-finite-math-only or -cl-fast-relaxed-math) so IEEE-754 NaN/Inf stay exact.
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

        var createdKernels = new List<DirectOpenClKernel>(11);
        try
        {
            DirectOpenClKernel Create(string name)
            {
                var kernel = new DirectOpenClKernel(context, program, name);
                createdKernels.Add(kernel);
                return kernel;
            }

            var compiled = new CompiledOpenClGeneratedFusedModule(
                program,
                Create("fused_rmsnorm_residual_f32"),
                Create("fused_layernorm_residual_f32"),
                Create("fused_bias_activation_row_f32"),
                Create("fused_rope_splithalf_f32"),
                Create("fused_rmsnorm_residual_rope_f32"),
                Create("fused_logsoftmax_ce_fwd_f32"),
                Create("fused_logsoftmax_ce_bwd_f32"),
                Create("accum_finite_flag_f32"),
                Create("device_predicated_halting_mask_f32"),
                Create("device_predicated_topk_mask_f32"),
                Create("device_scalar_adamw_update_f32"),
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

    private void DisposeGeneratedFusedKernels()
    {
        object? gate = Volatile.Read(ref _generatedFusedLock);
        if (gate is null)
            return;

        lock (gate)
        {
            CompiledOpenClGeneratedFusedModule? compiled = Interlocked.Exchange(ref _generatedFusedModule, null);
            compiled?.Dispose();
        }
    }

    private int SelectOpenClRowReductionLocalSize(DirectOpenClKernel kernel, int cols)
    {
        int desired = cols <= 64 ? 64 : (cols <= 128 ? 128 : 256);
        int clamped = ClampLocalSizeForKernel(kernel, desired, localElementBytes: 0);
        int limit = Math.Max(1, Math.Min(256, clamped));
        int pow2 = 1;
        while ((pow2 << 1) <= limit)
            pow2 <<= 1;
        return pow2;
    }

    private static int ComputeOpenClRowGlobalSize(int rows, int localSize)
    {
        int maxGroups = int.MaxValue / localSize;
        int groups = Math.Min(rows, Math.Max(1, maxGroups));
        return groups * localSize;
    }

    private void LaunchOpenClGridStride1D(DirectOpenClKernel kernel, int workCount)
    {
        int localSize = ClampLocalSizeForKernel(kernel, CalculateOptimalWorkGroupSize1D(workCount), localElementBytes: 0);
        localSize = Math.Max(1, Math.Min(256, localSize));
        long groups = ((long)workCount + localSize - 1L) / localSize;
        int cappedGroups = (int)Math.Min(4096L, Math.Max(1L, groups));
        kernel.Execute1D(cappedGroups * localSize, localSize);
    }

    private static IntPtr GetOpenClFusedBufferHandle(DirectOpenClContext context, IGpuBuffer buffer, string paramName)
    {
        if (buffer is DirectOpenClGpuBuffer floatBuf)
        {
            if (floatBuf.IsReleased || floatBuf.Buffer.Handle == IntPtr.Zero || !ReferenceEquals(floatBuf.Buffer.OwningContext, context))
                throw new ArgumentException("GPU buffer does not belong to this OpenCL backend or has been released.", paramName);
            return floatBuf.Buffer.Handle;
        }
        if (buffer is DirectOpenClGpuByteBuffer byteBuf)
        {
            if (byteBuf.Buffer.Handle == IntPtr.Zero || !ReferenceEquals(byteBuf.Buffer.OwningContext, context))
                throw new ArgumentException("GPU byte buffer does not belong to this OpenCL backend or has been released.", paramName);
            return byteBuf.Buffer.Handle;
        }
        throw new ArgumentException("GPU buffer is not an OpenCL buffer.", paramName);
    }

    /// <inheritdoc/>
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
        if (rows <= 0 || cols <= 0)
            return false;
        CompiledOpenClGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || !mod.RmsNormResidual.FitsDeviceLocalMemory)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, cols, nameof(gamma));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(rmsOut, rows, nameof(rmsOut));

        IntPtr hX = GetOpenClFusedBufferHandle(context, input, nameof(input));
        IntPtr hRes = GetOpenClFusedBufferHandle(context, residual, nameof(residual));
        IntPtr hGamma = GetOpenClFusedBufferHandle(context, gamma, nameof(gamma));
        IntPtr hOut = GetOpenClFusedBufferHandle(context, output, nameof(output));
        IntPtr hRms = GetOpenClFusedBufferHandle(context, rmsOut, nameof(rmsOut));

        DirectOpenClKernel k = mod.RmsNormResidual;
        int localSize = SelectOpenClRowReductionLocalSize(k, cols);
        int globalSize = ComputeOpenClRowGlobalSize(rows, localSize);

        uint arg = 0;
        k.SetArg(arg++, hX);
        k.SetArg(arg++, hRes);
        k.SetArg(arg++, hGamma);
        k.SetArg(arg++, hOut);
        k.SetArg(arg++, hRms);
        k.SetArg(arg++, rows);
        k.SetArg(arg++, cols);
        k.SetArg(arg, epsilon);
        k.Execute1D(globalSize, localSize);
        return true;
    }

    /// <inheritdoc/>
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
        if (rows <= 0 || cols <= 0)
            return false;
        CompiledOpenClGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || !mod.LayerNormResidual.FitsDeviceLocalMemory)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, cols, nameof(gamma));
        GpuBufferCapacity.Require(beta, cols, nameof(beta));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(meanOut, rows, nameof(meanOut));
        GpuBufferCapacity.Require(invStdOut, rows, nameof(invStdOut));

        IntPtr hX = GetOpenClFusedBufferHandle(context, input, nameof(input));
        IntPtr hRes = GetOpenClFusedBufferHandle(context, residual, nameof(residual));
        IntPtr hGamma = GetOpenClFusedBufferHandle(context, gamma, nameof(gamma));
        IntPtr hBeta = GetOpenClFusedBufferHandle(context, beta, nameof(beta));
        IntPtr hOut = GetOpenClFusedBufferHandle(context, output, nameof(output));
        IntPtr hMean = GetOpenClFusedBufferHandle(context, meanOut, nameof(meanOut));
        IntPtr hInvStd = GetOpenClFusedBufferHandle(context, invStdOut, nameof(invStdOut));

        DirectOpenClKernel k = mod.LayerNormResidual;
        int localSize = SelectOpenClRowReductionLocalSize(k, cols);
        int globalSize = ComputeOpenClRowGlobalSize(rows, localSize);

        uint arg = 0;
        k.SetArg(arg++, hX);
        k.SetArg(arg++, hRes);
        k.SetArg(arg++, hGamma);
        k.SetArg(arg++, hBeta);
        k.SetArg(arg++, hOut);
        k.SetArg(arg++, hMean);
        k.SetArg(arg++, hInvStd);
        k.SetArg(arg++, rows);
        k.SetArg(arg++, cols);
        k.SetArg(arg, epsilon);
        k.Execute1D(globalSize, localSize);
        return true;
    }

    /// <inheritdoc/>
    bool IFusedRowKernelBackend.TryFusedBiasActivationRow(
        IGpuBuffer input,
        IGpuBuffer bias,
        IGpuBuffer output,
        int rows,
        int cols,
        CompiledFusedKernels.RowActivationKind activationKind)
        => TryLaunchFusedBiasActivationRowCore(input, bias, output, rows, cols, (int)activationKind);

    /// <inheritdoc/>
    bool IBiasActivationBackend.TryBiasAddActivation(
        IGpuBuffer A,
        IGpuBuffer bias,
        IGpuBuffer C,
        int M,
        int N,
        FusedActivationType activation)
    {
        int actKind = activation switch
        {
            FusedActivationType.None => 0,
            FusedActivationType.ReLU => 1,
            FusedActivationType.GELU => 2,
            FusedActivationType.Swish => 3,
            FusedActivationType.Sigmoid => 4,
            FusedActivationType.Tanh => 5,
            _ => -1
        };
        if (actKind < 0)
            return false;
        return TryLaunchFusedBiasActivationRowCore(A, bias, C, M, N, actKind);
    }

    private bool TryLaunchFusedBiasActivationRowCore(
        IGpuBuffer input,
        IGpuBuffer bias,
        IGpuBuffer output,
        int rows,
        int cols,
        int actKind)
    {
        if (rows <= 0 || cols <= 0 || (uint)actKind > 5u)
            return false;
        CompiledOpenClGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(bias, cols, nameof(bias));
        GpuBufferCapacity.Require(output, total, nameof(output));

        IntPtr hX = GetOpenClFusedBufferHandle(context, input, nameof(input));
        IntPtr hBias = GetOpenClFusedBufferHandle(context, bias, nameof(bias));
        IntPtr hOut = GetOpenClFusedBufferHandle(context, output, nameof(output));

        DirectOpenClKernel k = mod.BiasActivationRow;
        uint arg = 0;
        k.SetArg(arg++, hX);
        k.SetArg(arg++, hBias);
        k.SetArg(arg++, hOut);
        k.SetArg(arg++, rows);
        k.SetArg(arg++, cols);
        k.SetArg(arg, actKind);
        LaunchOpenClGridStride1D(k, total);
        return true;
    }

    /// <inheritdoc/>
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
        if (outerCount <= 0 || seqLen <= 0 || headDim <= 0 || trigStride <= 0 || (headDim & 1) != 0)
            return false;
        CompiledOpenClGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null)
            return false;

        int total = checked(outerCount * seqLen * headDim);
        int halfDim = headDim >> 1;
        int requiredTrig = checked((seqLen - 1) * trigStride + halfDim);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(cos, requiredTrig, nameof(cos));
        GpuBufferCapacity.Require(sin, requiredTrig, nameof(sin));

        IntPtr hX = GetOpenClFusedBufferHandle(context, input, nameof(input));
        IntPtr hCos = GetOpenClFusedBufferHandle(context, cos, nameof(cos));
        IntPtr hSin = GetOpenClFusedBufferHandle(context, sin, nameof(sin));
        IntPtr hOut = GetOpenClFusedBufferHandle(context, output, nameof(output));
        float sinSign = inverseAdjoint ? -1.0f : 1.0f;

        DirectOpenClKernel k = mod.RotarySplitHalf;
        uint arg = 0;
        k.SetArg(arg++, hX);
        k.SetArg(arg++, hCos);
        k.SetArg(arg++, hSin);
        k.SetArg(arg++, hOut);
        k.SetArg(arg++, outerCount);
        k.SetArg(arg++, seqLen);
        k.SetArg(arg++, headDim);
        k.SetArg(arg++, trigStride);
        k.SetArg(arg, sinSign);
        LaunchOpenClGridStride1D(k, total >> 1);
        return true;
    }

    /// <inheritdoc/>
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
        if (outerCount <= 0 || seqLen <= 0 || headDim <= 0 || headDim > 2048 || trigStride <= 0 || (headDim & 1) != 0)
            return false;
        CompiledOpenClGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || !mod.RmsNormResidualRope.FitsDeviceLocalMemory)
            return false;

        int sharedNormBytes = headDim * sizeof(float);
        if (context.LocalMemSize > 0 && (ulong)(sharedNormBytes + 256 * sizeof(float)) > context.LocalMemSize)
            return false;

        int total = checked(outerCount * seqLen * headDim);
        int halfDim = headDim >> 1;
        int requiredTrig = checked((seqLen - 1) * trigStride + halfDim);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, headDim, nameof(gamma));
        GpuBufferCapacity.Require(cos, requiredTrig, nameof(cos));
        GpuBufferCapacity.Require(sin, requiredTrig, nameof(sin));
        GpuBufferCapacity.Require(ropeOut, total, nameof(ropeOut));

        IntPtr hX = GetOpenClFusedBufferHandle(context, input, nameof(input));
        IntPtr hRes = GetOpenClFusedBufferHandle(context, residual, nameof(residual));
        IntPtr hGamma = GetOpenClFusedBufferHandle(context, gamma, nameof(gamma));
        IntPtr hCos = GetOpenClFusedBufferHandle(context, cos, nameof(cos));
        IntPtr hSin = GetOpenClFusedBufferHandle(context, sin, nameof(sin));
        IntPtr hOut = GetOpenClFusedBufferHandle(context, ropeOut, nameof(ropeOut));

        DirectOpenClKernel k = mod.RmsNormResidualRope;
        int rows = checked(outerCount * seqLen);
        int localSize = SelectOpenClRowReductionLocalSize(k, headDim);
        int globalSize = ComputeOpenClRowGlobalSize(rows, localSize);

        uint arg = 0;
        k.SetArg(arg++, hX);
        k.SetArg(arg++, hRes);
        k.SetArg(arg++, hGamma);
        k.SetArg(arg++, hCos);
        k.SetArg(arg++, hSin);
        k.SetArg(arg++, hOut);
        k.SetArg(arg++, outerCount);
        k.SetArg(arg++, seqLen);
        k.SetArg(arg++, headDim);
        k.SetArg(arg++, trigStride);
        k.SetArg(arg++, epsilon);
        k.SetLocalArg(arg, sharedNormBytes);
        k.Execute1D(globalSize, localSize);
        return true;
    }

    /// <inheritdoc/>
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
        if (rows <= 0 || cols <= 0)
            return false;
        CompiledOpenClGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || !mod.LogSoftmaxCeFwd.FitsDeviceLocalMemory)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(targetProbs, total, nameof(targetProbs));
        GpuBufferCapacity.Require(rowMaxOut, rows, nameof(rowMaxOut));
        GpuBufferCapacity.Require(rowShiftedLseOut, rows, nameof(rowShiftedLseOut));
        GpuBufferCapacity.Require(rowLossesOut, rows, nameof(rowLossesOut));
        GpuBufferCapacity.Require(rowActiveOut, rows, nameof(rowActiveOut));

        IntPtr hLogits = GetOpenClFusedBufferHandle(context, logits, nameof(logits));
        IntPtr hTarget = GetOpenClFusedBufferHandle(context, targetProbs, nameof(targetProbs));
        IntPtr hRowMax = GetOpenClFusedBufferHandle(context, rowMaxOut, nameof(rowMaxOut));
        IntPtr hRowLse = GetOpenClFusedBufferHandle(context, rowShiftedLseOut, nameof(rowShiftedLseOut));
        IntPtr hRowLosses = GetOpenClFusedBufferHandle(context, rowLossesOut, nameof(rowLossesOut));
        IntPtr hRowActive = GetOpenClFusedBufferHandle(context, rowActiveOut, nameof(rowActiveOut));

        DirectOpenClKernel k = mod.LogSoftmaxCeFwd;
        int localSize = SelectOpenClRowReductionLocalSize(k, cols);
        int globalSize = ComputeOpenClRowGlobalSize(rows, localSize);

        uint arg = 0;
        k.SetArg(arg++, hLogits);
        k.SetArg(arg++, hTarget);
        k.SetArg(arg++, hRowMax);
        k.SetArg(arg++, hRowLse);
        k.SetArg(arg++, hRowLosses);
        k.SetArg(arg++, hRowActive);
        k.SetArg(arg++, rows);
        k.SetArg(arg, cols);
        k.Execute1D(globalSize, localSize);
        return true;
    }

    /// <inheritdoc/>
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
        if (rows <= 0 || cols <= 0)
            return false;
        CompiledOpenClGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || !mod.LogSoftmaxCeBwd.FitsDeviceLocalMemory)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(gradOut, 1, nameof(gradOut));
        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(targetProbs, total, nameof(targetProbs));
        GpuBufferCapacity.Require(rowMax, rows, nameof(rowMax));
        GpuBufferCapacity.Require(rowShiftedLse, rows, nameof(rowShiftedLse));
        GpuBufferCapacity.Require(gradLogits, total, nameof(gradLogits));

        IntPtr hGradOut = GetOpenClFusedBufferHandle(context, gradOut, nameof(gradOut));
        IntPtr hLogits = GetOpenClFusedBufferHandle(context, logits, nameof(logits));
        IntPtr hTarget = GetOpenClFusedBufferHandle(context, targetProbs, nameof(targetProbs));
        IntPtr hRowMax = GetOpenClFusedBufferHandle(context, rowMax, nameof(rowMax));
        IntPtr hRowLse = GetOpenClFusedBufferHandle(context, rowShiftedLse, nameof(rowShiftedLse));
        IntPtr hGradLogits = GetOpenClFusedBufferHandle(context, gradLogits, nameof(gradLogits));

        DirectOpenClKernel k = mod.LogSoftmaxCeBwd;
        int localSize = SelectOpenClRowReductionLocalSize(k, cols);
        int globalSize = ComputeOpenClRowGlobalSize(rows, localSize);

        uint arg = 0;
        k.SetArg(arg++, hGradOut);
        k.SetArg(arg++, hLogits);
        k.SetArg(arg++, hTarget);
        k.SetArg(arg++, hRowMax);
        k.SetArg(arg++, hRowLse);
        k.SetArg(arg++, hGradLogits);
        k.SetArg(arg++, rows);
        k.SetArg(arg++, cols);
        k.SetArg(arg, overallScale);
        k.Execute1D(globalSize, localSize);
        return true;
    }

    /// <inheritdoc/>
    bool IDevicePredicatedMaskBackend.TryAccumulateFiniteFlag(
        IGpuBuffer data,
        IGpuBuffer isFiniteFlagInt32,
        int count)
    {
        if (count <= 0)
            return false;
        if (isFiniteFlagInt32 is null)
            throw new ArgumentNullException(nameof(isFiniteFlagInt32));
        if (isFiniteFlagInt32.SizeInBytes < sizeof(int))
            return false;
        CompiledOpenClGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null)
            return false;

        GpuBufferCapacity.Require(data, count, nameof(data));
        IntPtr hData = GetOpenClFusedBufferHandle(context, data, nameof(data));
        IntPtr hFlag = GetOpenClFusedBufferHandle(context, isFiniteFlagInt32, nameof(isFiniteFlagInt32));

        DirectOpenClKernel k = mod.AccumFiniteFlag;
        uint arg = 0;
        k.SetArg(arg++, hData);
        k.SetArg(arg++, hFlag);
        k.SetArg(arg, count);
        LaunchOpenClGridStride1D(k, count);
        return true;
    }

    /// <inheritdoc/>
    bool IDevicePredicatedMaskBackend.TryComputePredicatedHaltingMask(
        IGpuBuffer haltingScores,
        IGpuBuffer activeMaskOut,
        int count,
        float threshold)
    {
        if (count <= 0)
            return false;
        CompiledOpenClGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null)
            return false;

        GpuBufferCapacity.Require(haltingScores, count, nameof(haltingScores));
        GpuBufferCapacity.Require(activeMaskOut, count, nameof(activeMaskOut));

        IntPtr hScores = GetOpenClFusedBufferHandle(context, haltingScores, nameof(haltingScores));
        IntPtr hOut = GetOpenClFusedBufferHandle(context, activeMaskOut, nameof(activeMaskOut));

        DirectOpenClKernel k = mod.HaltingMask;
        uint arg = 0;
        k.SetArg(arg++, hScores);
        k.SetArg(arg++, hOut);
        k.SetArg(arg++, count);
        k.SetArg(arg, threshold);
        LaunchOpenClGridStride1D(k, count);
        return true;
    }

    /// <inheritdoc/>
    bool IDevicePredicatedMaskBackend.TryComputePredicatedTopKMask(
        IGpuBuffer scores,
        IGpuBuffer topKMaskOut,
        int rows,
        int cols,
        int k)
    {
        if (rows <= 0 || cols <= 0)
            return false;
        CompiledOpenClGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(scores, total, nameof(scores));
        GpuBufferCapacity.Require(topKMaskOut, total, nameof(topKMaskOut));

        IntPtr hScores = GetOpenClFusedBufferHandle(context, scores, nameof(scores));
        IntPtr hOut = GetOpenClFusedBufferHandle(context, topKMaskOut, nameof(topKMaskOut));

        DirectOpenClKernel kernel = mod.TopKMask;
        uint arg = 0;
        kernel.SetArg(arg++, hScores);
        kernel.SetArg(arg++, hOut);
        kernel.SetArg(arg++, rows);
        kernel.SetArg(arg++, cols);
        kernel.SetArg(arg, k);
        LaunchOpenClGridStride1D(kernel, rows);
        return true;
    }

    /// <inheritdoc/>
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
        if (isFiniteFlagInt32 is null)
            throw new ArgumentNullException(nameof(isFiniteFlagInt32));
        if (isFiniteFlagInt32.SizeInBytes < sizeof(int))
            return false;
        CompiledOpenClGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null)
            return false;

        GpuBufferCapacity.Require(param, count, nameof(param));
        GpuBufferCapacity.Require(grad, count, nameof(grad));
        GpuBufferCapacity.Require(expAvg, count, nameof(expAvg));
        GpuBufferCapacity.Require(expAvgSq, count, nameof(expAvgSq));
        GpuBufferCapacity.Require(scheduleScalars, 6, nameof(scheduleScalars));

        IntPtr hParam = GetOpenClFusedBufferHandle(context, param, nameof(param));
        IntPtr hGrad = GetOpenClFusedBufferHandle(context, grad, nameof(grad));
        IntPtr hM = GetOpenClFusedBufferHandle(context, expAvg, nameof(expAvg));
        IntPtr hV = GetOpenClFusedBufferHandle(context, expAvgSq, nameof(expAvgSq));
        IntPtr hSched = GetOpenClFusedBufferHandle(context, scheduleScalars, nameof(scheduleScalars));
        IntPtr hFlag = GetOpenClFusedBufferHandle(context, isFiniteFlagInt32, nameof(isFiniteFlagInt32));

        DirectOpenClKernel k = mod.DeviceScalarAdamW;
        uint arg = 0;
        k.SetArg(arg++, hParam);
        k.SetArg(arg++, hGrad);
        k.SetArg(arg++, hM);
        k.SetArg(arg++, hV);
        k.SetArg(arg++, hSched);
        k.SetArg(arg++, hFlag);
        k.SetArg(arg++, count);
        k.SetArg(arg, epsilon);
        LaunchOpenClGridStride1D(k, count);
        return true;
    }

    private sealed class CompiledOpenClGeneratedFusedModule : IDisposable
    {
        private DirectOpenClProgram? _program;
        private DirectOpenClKernel[]? _kernels;

        internal CompiledOpenClGeneratedFusedModule(
            DirectOpenClProgram program,
            DirectOpenClKernel rmsNormResidual,
            DirectOpenClKernel layerNormResidual,
            DirectOpenClKernel biasActivationRow,
            DirectOpenClKernel rotarySplitHalf,
            DirectOpenClKernel rmsNormResidualRope,
            DirectOpenClKernel logSoftmaxCeFwd,
            DirectOpenClKernel logSoftmaxCeBwd,
            DirectOpenClKernel accumFiniteFlag,
            DirectOpenClKernel haltingMask,
            DirectOpenClKernel topKMask,
            DirectOpenClKernel deviceScalarAdamW,
            DirectOpenClKernel[] kernels)
        {
            _program = program;
            RmsNormResidual = rmsNormResidual;
            LayerNormResidual = layerNormResidual;
            BiasActivationRow = biasActivationRow;
            RotarySplitHalf = rotarySplitHalf;
            RmsNormResidualRope = rmsNormResidualRope;
            LogSoftmaxCeFwd = logSoftmaxCeFwd;
            LogSoftmaxCeBwd = logSoftmaxCeBwd;
            AccumFiniteFlag = accumFiniteFlag;
            HaltingMask = haltingMask;
            TopKMask = topKMask;
            DeviceScalarAdamW = deviceScalarAdamW;
            _kernels = kernels;
        }

        internal DirectOpenClKernel RmsNormResidual { get; }
        internal DirectOpenClKernel LayerNormResidual { get; }
        internal DirectOpenClKernel BiasActivationRow { get; }
        internal DirectOpenClKernel RotarySplitHalf { get; }
        internal DirectOpenClKernel RmsNormResidualRope { get; }
        internal DirectOpenClKernel LogSoftmaxCeFwd { get; }
        internal DirectOpenClKernel LogSoftmaxCeBwd { get; }
        internal DirectOpenClKernel AccumFiniteFlag { get; }
        internal DirectOpenClKernel HaltingMask { get; }
        internal DirectOpenClKernel TopKMask { get; }
        internal DirectOpenClKernel DeviceScalarAdamW { get; }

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
