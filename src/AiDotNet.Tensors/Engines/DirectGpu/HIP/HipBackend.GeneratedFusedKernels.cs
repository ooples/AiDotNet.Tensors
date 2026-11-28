// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;
using FusedActivationType = AiDotNet.Tensors.Engines.FusedActivationType;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

public sealed partial class HipBackend : IFusedRowKernelBackend, IDevicePredicatedMaskBackend, IBiasActivationBackend
{
    private const string GeneratedFusedModuleName = "aidn_hip_generated_fused_kernels";

    private static string? s_lazyGeneratedFusedHipSource;

    private static string GeneratedFusedHipSource => s_lazyGeneratedFusedHipSource ??= GeneratedKernelUtf8.Decode(@"
#define AIDN_ROW_ACT_NONE 0
#define AIDN_ROW_ACT_RELU 1
#define AIDN_ROW_ACT_GELU 2
#define AIDN_ROW_ACT_SWISH 3
#define AIDN_ROW_ACT_SIGMOID 4
#define AIDN_ROW_ACT_TANH 5

__device__ __forceinline__ int aidn_is_nan_f32(float v) {
    unsigned int bits = __float_as_uint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

__device__ __forceinline__ float aidn_max_f32(float a, float b) {
    if (aidn_is_nan_f32(a)) return a;
    if (aidn_is_nan_f32(b)) return b;
    return (b > a) ? b : a;
}

__device__ __forceinline__ float aidn_wg_reduce_sum(float val, float* sdata, int tid, int blockSize) {
    sdata[tid] = val;
    __syncthreads();
    for (int stride = blockSize >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }
    float total = sdata[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float aidn_wg_reduce_max(float val, float* sdata, int tid, int blockSize) {
    sdata[tid] = val;
    __syncthreads();
    for (int stride = blockSize >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] = aidn_max_f32(sdata[tid], sdata[tid + stride]);
        }
        __syncthreads();
    }
    float res = sdata[0];
    __syncthreads();
    return res;
}

extern ""C"" __global__ void fused_rmsnorm_residual_f32(
    const float* x,
    const float* residual,
    const float* gamma,
    float* output,
    float* rms_out,
    int rows,
    int cols,
    float eps)
{
    __shared__ float sdata[256];
    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        float localSq = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float s = x[baseIdx + c] + residual[baseIdx + c];
            localSq += s * s;
        }
        float totalSq = aidn_wg_reduce_sum(localSq, sdata, tid, blockSize);
        float rms = sqrtf(totalSq / (float)cols + eps);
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

extern ""C"" __global__ void fused_layernorm_residual_f32(
    const float* x,
    const float* residual,
    const float* gamma,
    const float* beta,
    float* output,
    float* mean_out,
    float* invstd_out,
    int rows,
    int cols,
    float eps)
{
    __shared__ float sdata[256];
    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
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
        float invStd = 1.0f / sqrtf(varVal + eps);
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

extern ""C"" __global__ void fused_bias_activation_row_f32(
    const float* x,
    const float* bias,
    float* output,
    int rows,
    int cols,
    int act_kind)
{
    int total = rows * cols;
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(blockDim.x * gridDim.x);
    for (int idx = tid; idx < total; idx += stride) {
        int c = idx % cols;
        float z = x[idx] + bias[c];
        float y = z;
        if (act_kind == AIDN_ROW_ACT_RELU) {
            y = (z > 0.0f) ? z : 0.0f;
        } else if (act_kind == AIDN_ROW_ACT_GELU) {
            y = 0.5f * z * (1.0f + tanhf(0.7978845608f * (z + 0.044715f * z * z * z)));
        } else if (act_kind == AIDN_ROW_ACT_SWISH) {
            y = z / (1.0f + expf(-z));
        } else if (act_kind == AIDN_ROW_ACT_SIGMOID) {
            y = 1.0f / (1.0f + expf(-z));
        } else if (act_kind == AIDN_ROW_ACT_TANH) {
            y = tanhf(z);
        }
        output[idx] = y;
    }
}

extern ""C"" __global__ void fused_rope_splithalf_f32(
    const float* x,
    const float* cos_tab,
    const float* sin_tab,
    float* output,
    int outer_count,
    int seq_len,
    int head_dim,
    int trig_stride,
    float sin_sign)
{
    int halfDim = head_dim >> 1;
    int totalPairs = outer_count * seq_len * halfDim;
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(blockDim.x * gridDim.x);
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

extern ""C"" __global__ void fused_rmsnorm_residual_rope_f32(
    const float* x,
    const float* residual,
    const float* gamma,
    const float* cos_tab,
    const float* sin_tab,
    float* rope_out,
    int outer_count,
    int seq_len,
    int head_dim,
    int trig_stride,
    float eps)
{
    extern __shared__ float s_norm[];
    __shared__ float sdata[256];
    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    int totalRows = outer_count * seq_len;
    int halfDim = head_dim >> 1;
    for (int row = (int)blockIdx.x; row < totalRows; row += (int)gridDim.x) {
        int s = row % seq_len;
        int baseIdx = row * head_dim;
        float localSq = 0.0f;
        for (int c = tid; c < head_dim; c += blockSize) {
            float u = x[baseIdx + c] + residual[baseIdx + c];
            localSq += u * u;
        }
        float sumSq = aidn_wg_reduce_sum(localSq, sdata, tid, blockSize);
        float invRms = 1.0f / sqrtf(sumSq / (float)head_dim + eps);
        for (int c = tid; c < head_dim; c += blockSize) {
            float u = x[baseIdx + c] + residual[baseIdx + c];
            s_norm[c] = u * invRms * gamma[c];
        }
        __syncthreads();
        for (int i = tid; i < halfDim; i += blockSize) {
            float a = s_norm[i];
            float b = s_norm[i + halfDim];
            int trigIdx = s * trig_stride + i;
            float cv = cos_tab[trigIdx];
            float sv = sin_tab[trigIdx];
            rope_out[baseIdx + i] = a * cv - b * sv;
            rope_out[baseIdx + halfDim + i] = b * cv + a * sv;
        }
        __syncthreads();
    }
}

extern ""C"" __global__ void fused_logsoftmax_ce_fwd_f32(
    const float* logits,
    const float* target_probs,
    float* row_max_out,
    float* row_shifted_lse_out,
    float* row_losses_out,
    float* row_active_out,
    int rows,
    int cols)
{
    __shared__ float sdata[256];
    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    float negInf = __uint_as_float(0xff800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        float localMax = negInf;
        for (int c = tid; c < cols; c += blockSize) {
            localMax = aidn_max_f32(localMax, logits[baseIdx + c]);
        }
        float rmax = aidn_wg_reduce_max(localMax, sdata, tid, blockSize);
        float localExp = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            localExp += expf(logits[baseIdx + c] - rmax);
        }
        float shiftedLse = logf(aidn_wg_reduce_sum(localExp, sdata, tid, blockSize));
        float localMass = 0.0f;
        float localLoss = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float t = target_probs[baseIdx + c];
            if (t != 0.0f) {
                localMass += fabsf(t);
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

extern ""C"" __global__ void fused_logsoftmax_ce_bwd_f32(
    const float* grad_out,
    const float* logits,
    const float* target_probs,
    const float* row_max,
    const float* row_shifted_lse,
    float* grad_logits,
    int rows,
    int cols,
    float overall_scale)
{
    __shared__ float sdata[256];
    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    float scale = grad_out[0] * overall_scale;
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        float localTargetSum = 0.0f;
        float localMass = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float t = target_probs[baseIdx + c];
            localTargetSum += t;
            localMass += fabsf(t);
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
                float prob = expf((logits[baseIdx + c] - rmax) - shiftedLse);
                grad_logits[baseIdx + c] = scale * (targetSum * prob - target_probs[baseIdx + c]);
            }
        }
    }
}

extern ""C"" __global__ void accum_finite_flag_f32(
    const float* data,
    int* is_finite_flag,
    int n)
{
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(blockDim.x * gridDim.x);
    int localBad = 0;
    for (int i = tid; i < n; i += stride) {
        unsigned int bits = __float_as_uint(data[i]);
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            localBad = 1;
            break;
        }
    }
    if (localBad != 0) {
        atomicExch(is_finite_flag, 0);
    }
}

extern ""C"" __global__ void device_predicated_halting_mask_f32(
    const float* halting_scores,
    float* active_mask_out,
    int n,
    float threshold)
{
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(blockDim.x * gridDim.x);
    for (int i = tid; i < n; i += stride) {
        active_mask_out[i] = (halting_scores[i] < threshold) ? 1.0f : 0.0f;
    }
}

extern ""C"" __global__ void device_predicated_topk_mask_f32(
    const float* scores,
    float* topk_mask_out,
    int rows,
    int cols,
    int k)
{
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(blockDim.x * gridDim.x);
    int effK = (k <= 0) ? 0 : ((k < cols) ? k : cols);
    for (int row = tid; row < rows; row += stride) {
        int baseIdx = row * cols;
        for (int c = 0; c < cols; c++) {
            float sc = scores[baseIdx + c];
            unsigned int bitsC = __float_as_uint(sc);
            bool nanC = ((bitsC & 0x7f800000u) == 0x7f800000u) && ((bitsC & 0x007fffffu) != 0u);
            int greaterCount = 0;
            for (int j = 0; j < cols; j++) {
                float sj = scores[baseIdx + j];
                unsigned int bitsJ = __float_as_uint(sj);
                bool nanJ = ((bitsJ & 0x7f800000u) == 0x7f800000u) && ((bitsJ & 0x007fffffu) != 0u);
                bool jBeatsC = (nanJ != nanC)
                    ? (!nanJ)
                    : (nanJ ? (j < c) : (sj > sc || (sj == sc && j < c)));
                if (jBeatsC) {
                    greaterCount++;
                }
            }
            topk_mask_out[baseIdx + c] = (greaterCount < effK) ? 1.0f : 0.0f;
        }
    }
}

extern ""C"" __global__ void device_scalar_adamw_update_f32(
    float* param,
    const float* grad,
    float* exp_avg,
    float* exp_avg_sq,
    const float* schedule_scalars,
    const int* is_finite_flag,
    int n,
    float eps)
{
    if (is_finite_flag[0] == 0) return;
    float lr = schedule_scalars[0];
    float wd = schedule_scalars[1];
    float beta1 = schedule_scalars[2];
    float beta2 = schedule_scalars[3];
    float bc1 = schedule_scalars[4];
    float bc2 = schedule_scalars[5];

    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(blockDim.x * gridDim.x);
    for (int i = tid; i < n; i += stride) {
        float g = grad[i];
        float p = param[i];
        float m = beta1 * exp_avg[i] + (1.0f - beta1) * g;
        float v = beta2 * exp_avg_sq[i] + (1.0f - beta2) * g * g;
        exp_avg[i] = m;
        exp_avg_sq[i] = v;
        param[i] = p * (1.0f - lr * wd) - lr * ((m / bc1) / (sqrtf(v / bc2) + eps));
    }
}
"u8);

    private object? _generatedFusedLock;
    private CompiledHipGeneratedFusedModule? _generatedFusedModule;
    private bool _generatedFusedCompileFailed;

    private object EnsureGeneratedFusedLock()
    {
        object? existing = Volatile.Read(ref _generatedFusedLock);
        if (existing is not null)
            return existing;
        var created = new object();
        return Interlocked.CompareExchange(ref _generatedFusedLock, created, null) ?? created;
    }

    private CompiledHipGeneratedFusedModule? EnsureGeneratedFusedKernelsLoaded()
    {
        if (_disposed || !IsAvailable)
            return null;

        CompiledHipGeneratedFusedModule? existing = Volatile.Read(ref _generatedFusedModule);
        if (existing is not null)
            return existing;
        if (Volatile.Read(ref _generatedFusedCompileFailed))
            return null;

        lock (EnsureGeneratedFusedLock())
        {
            if (_disposed || !IsAvailable || _generatedFusedCompileFailed)
                return null;
            if (_generatedFusedModule is not null)
                return _generatedFusedModule;

            try
            {
                ((IThreadContextBackend)this).EnsureContextCurrent();
                CompiledHipGeneratedFusedModule compiled = CompileGeneratedFusedModule();
                Volatile.Write(ref _generatedFusedModule, compiled);
                return compiled;
            }
            catch (Exception ex)
            {
                _generatedFusedCompileFailed = true;
                System.Diagnostics.Trace.TraceWarning(
                    $"HIP generated fused kernels failed to compile: {ex.Message}");
                return null;
            }
        }
    }

    private CompiledHipGeneratedFusedModule CompileGeneratedFusedModule()
    {
        string preparedSource = HipKernelSourceCompatibility.Prepare(GeneratedFusedHipSource);
        IntPtr program = IntPtr.Zero;
        HipRtcResult rtcResult = HipNativeBindings.hiprtcCreateProgram(
            ref program, preparedSource, GeneratedFusedModuleName,
            0, IntPtr.Zero, IntPtr.Zero);
        if (rtcResult != HipRtcResult.Success)
            throw new InvalidOperationException($"hiprtcCreateProgram failed: {rtcResult}.");

        IntPtr code = IntPtr.Zero;
        IntPtr module = IntPtr.Zero;
        var registeredFunctions = new List<IntPtr>(11);
        try
        {
            string flags = !string.IsNullOrWhiteSpace(_architectureTarget)
                ? HipMfmaKernel.GetCompileFlags(_architectureTarget)
                : HipMfmaKernel.GetCompileFlags(_architecture);
            // Omit -ffast-math so IEEE-754 NaN/Inf detection and comparisons stay exact.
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
                throw new InvalidOperationException(
                    $"HIPRTC failed to compile generated fused module: {rtcResult}. {log}");
            }

            UIntPtr codeSize = UIntPtr.Zero;
            rtcResult = HipNativeBindings.hiprtcGetCodeSize(program, ref codeSize);
            ulong nativeBytes = codeSize.ToUInt64();
            if (rtcResult != HipRtcResult.Success || nativeBytes == 0 || nativeBytes > int.MaxValue)
                throw new InvalidOperationException($"HIPRTC returned an invalid code object size: {nativeBytes}.");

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

            var compiled = new CompiledHipGeneratedFusedModule(
                module,
                Resolve("fused_rmsnorm_residual_f32"),
                Resolve("fused_layernorm_residual_f32"),
                Resolve("fused_bias_activation_row_f32"),
                Resolve("fused_rope_splithalf_f32"),
                Resolve("fused_rmsnorm_residual_rope_f32"),
                Resolve("fused_logsoftmax_ce_fwd_f32"),
                Resolve("fused_logsoftmax_ce_bwd_f32"),
                Resolve("accum_finite_flag_f32"),
                Resolve("device_predicated_halting_mask_f32"),
                Resolve("device_predicated_topk_mask_f32"),
                Resolve("device_scalar_adamw_update_f32"),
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

    private void DisposeGeneratedFusedKernels()
    {
        object? gate = Volatile.Read(ref _generatedFusedLock);
        if (gate is null)
            return;

        lock (gate)
        {
            CompiledHipGeneratedFusedModule? compiled = Interlocked.Exchange(ref _generatedFusedModule, null);
            compiled?.Dispose();
        }
    }

    private uint SelectHipRowReductionBlockSize(int cols)
    {
        int maxBlock = _deviceProps.MaxThreadsPerBlock > 0 ? _deviceProps.MaxThreadsPerBlock : 256;
        int desired = cols <= 64 ? 64 : (cols <= 128 ? 128 : 256);
        int limit = Math.Min(desired, Math.Min(256, maxBlock));
        int pow2 = 1;
        while ((pow2 << 1) <= limit)
            pow2 <<= 1;
        return (uint)pow2;
    }

    private uint SelectHipPointwiseBlockSize()
    {
        int maxBlock = _deviceProps.MaxThreadsPerBlock > 0 ? _deviceProps.MaxThreadsPerBlock : 256;
        return (uint)Math.Max(1, Math.Min(256, maxBlock));
    }

    private IntPtr GetHipFusedBufferHandle(IGpuBuffer buffer, string paramName)
    {
        if (buffer is HipGpuBuffer hipBuf)
        {
            if (hipBuf.IsReleased || hipBuf.Handle == IntPtr.Zero || !ReferenceEquals(hipBuf.OwningBackend, this))
                throw new ArgumentException("GPU buffer does not belong to this HIP backend or has been released.", paramName);
            return hipBuf.Handle;
        }
        if (buffer is HipGpuByteBuffer byteBuf)
        {
            if (byteBuf.Handle == IntPtr.Zero)
                throw new ArgumentException("GPU byte buffer has been released.", paramName);
            return byteBuf.Handle;
        }
        throw new ArgumentException("GPU buffer is not a HIP buffer.", paramName);
    }

    /// <inheritdoc/>
    unsafe bool IFusedRowKernelBackend.TryFusedRmsNormResidual(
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
        CompiledHipGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded();
        if (mod is null)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, cols, nameof(gamma));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(rmsOut, rows, nameof(rmsOut));

        IntPtr pX = GetHipFusedBufferHandle(input, nameof(input));
        IntPtr pRes = GetHipFusedBufferHandle(residual, nameof(residual));
        IntPtr pGamma = GetHipFusedBufferHandle(gamma, nameof(gamma));
        IntPtr pOut = GetHipFusedBufferHandle(output, nameof(output));
        IntPtr pRms = GetHipFusedBufferHandle(rmsOut, nameof(rmsOut));
        int r = rows;
        int c = cols;
        float eps = epsilon;

        void** args = stackalloc void*[8];
        args[0] = &pX;
        args[1] = &pRes;
        args[2] = &pGamma;
        args[3] = &pOut;
        args[4] = &pRms;
        args[5] = &r;
        args[6] = &c;
        args[7] = &eps;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(cols);
        LaunchKernel(mod.RmsNormResidual, (uint)rows, blockX, args);
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IFusedRowKernelBackend.TryFusedLayerNormResidual(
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
        CompiledHipGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded();
        if (mod is null)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, cols, nameof(gamma));
        GpuBufferCapacity.Require(beta, cols, nameof(beta));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(meanOut, rows, nameof(meanOut));
        GpuBufferCapacity.Require(invStdOut, rows, nameof(invStdOut));

        IntPtr pX = GetHipFusedBufferHandle(input, nameof(input));
        IntPtr pRes = GetHipFusedBufferHandle(residual, nameof(residual));
        IntPtr pGamma = GetHipFusedBufferHandle(gamma, nameof(gamma));
        IntPtr pBeta = GetHipFusedBufferHandle(beta, nameof(beta));
        IntPtr pOut = GetHipFusedBufferHandle(output, nameof(output));
        IntPtr pMean = GetHipFusedBufferHandle(meanOut, nameof(meanOut));
        IntPtr pInvStd = GetHipFusedBufferHandle(invStdOut, nameof(invStdOut));
        int r = rows;
        int c = cols;
        float eps = epsilon;

        void** args = stackalloc void*[10];
        args[0] = &pX;
        args[1] = &pRes;
        args[2] = &pGamma;
        args[3] = &pBeta;
        args[4] = &pOut;
        args[5] = &pMean;
        args[6] = &pInvStd;
        args[7] = &r;
        args[8] = &c;
        args[9] = &eps;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(cols);
        LaunchKernel(mod.LayerNormResidual, (uint)rows, blockX, args);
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

    private unsafe bool TryLaunchFusedBiasActivationRowCore(
        IGpuBuffer input,
        IGpuBuffer bias,
        IGpuBuffer output,
        int rows,
        int cols,
        int actKind)
    {
        if (rows <= 0 || cols <= 0 || (uint)actKind > 5u)
            return false;
        CompiledHipGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded();
        if (mod is null)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(bias, cols, nameof(bias));
        GpuBufferCapacity.Require(output, total, nameof(output));

        IntPtr pX = GetHipFusedBufferHandle(input, nameof(input));
        IntPtr pBias = GetHipFusedBufferHandle(bias, nameof(bias));
        IntPtr pOut = GetHipFusedBufferHandle(output, nameof(output));
        int r = rows;
        int c = cols;
        int act = actKind;

        void** args = stackalloc void*[6];
        args[0] = &pX;
        args[1] = &pBias;
        args[2] = &pOut;
        args[3] = &r;
        args[4] = &c;
        args[5] = &act;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipPointwiseBlockSize();
        uint gridX = (uint)Math.Min(4096L, Math.Max(1L, ((long)total + blockX - 1L) / blockX));
        LaunchKernel(mod.BiasActivationRow, gridX, blockX, args);
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IFusedRowKernelBackend.TryFusedRotarySplitHalf(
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
        CompiledHipGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded();
        if (mod is null)
            return false;

        int total = checked(outerCount * seqLen * headDim);
        int halfDim = headDim >> 1;
        int requiredTrig = checked((seqLen - 1) * trigStride + halfDim);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(cos, requiredTrig, nameof(cos));
        GpuBufferCapacity.Require(sin, requiredTrig, nameof(sin));

        IntPtr pX = GetHipFusedBufferHandle(input, nameof(input));
        IntPtr pCos = GetHipFusedBufferHandle(cos, nameof(cos));
        IntPtr pSin = GetHipFusedBufferHandle(sin, nameof(sin));
        IntPtr pOut = GetHipFusedBufferHandle(output, nameof(output));
        int o = outerCount;
        int s = seqLen;
        int d = headDim;
        int ts = trigStride;
        float sign = inverseAdjoint ? -1.0f : 1.0f;

        void** args = stackalloc void*[9];
        args[0] = &pX;
        args[1] = &pCos;
        args[2] = &pSin;
        args[3] = &pOut;
        args[4] = &o;
        args[5] = &s;
        args[6] = &d;
        args[7] = &ts;
        args[8] = &sign;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        int totalPairs = total >> 1;
        uint blockX = SelectHipPointwiseBlockSize();
        uint gridX = (uint)Math.Min(4096L, Math.Max(1L, ((long)totalPairs + blockX - 1L) / blockX));
        LaunchKernel(mod.RotarySplitHalf, gridX, blockX, args);
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IFusedRowKernelBackend.TryFusedRmsNormResidualRope(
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
        CompiledHipGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded();
        if (mod is null)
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

        IntPtr pX = GetHipFusedBufferHandle(input, nameof(input));
        IntPtr pRes = GetHipFusedBufferHandle(residual, nameof(residual));
        IntPtr pGamma = GetHipFusedBufferHandle(gamma, nameof(gamma));
        IntPtr pCos = GetHipFusedBufferHandle(cos, nameof(cos));
        IntPtr pSin = GetHipFusedBufferHandle(sin, nameof(sin));
        IntPtr pOut = GetHipFusedBufferHandle(ropeOut, nameof(ropeOut));
        int o = outerCount;
        int s = seqLen;
        int d = headDim;
        int ts = trigStride;
        float eps = epsilon;

        void** args = stackalloc void*[11];
        args[0] = &pX;
        args[1] = &pRes;
        args[2] = &pGamma;
        args[3] = &pCos;
        args[4] = &pSin;
        args[5] = &pOut;
        args[6] = &o;
        args[7] = &s;
        args[8] = &d;
        args[9] = &ts;
        args[10] = &eps;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(headDim);
        uint rows = (uint)checked(outerCount * seqLen);
        uint sharedMemBytes = (uint)(headDim * sizeof(float));
        LaunchKernelWithSharedMem(mod.RmsNormResidualRope, rows, blockX, sharedMemBytes, args);
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IFusedRowKernelBackend.TryFusedLogSoftmaxCrossEntropyForward(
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
        CompiledHipGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded();
        if (mod is null)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(targetProbs, total, nameof(targetProbs));
        GpuBufferCapacity.Require(rowMaxOut, rows, nameof(rowMaxOut));
        GpuBufferCapacity.Require(rowShiftedLseOut, rows, nameof(rowShiftedLseOut));
        GpuBufferCapacity.Require(rowLossesOut, rows, nameof(rowLossesOut));
        GpuBufferCapacity.Require(rowActiveOut, rows, nameof(rowActiveOut));

        IntPtr pLogits = GetHipFusedBufferHandle(logits, nameof(logits));
        IntPtr pTarget = GetHipFusedBufferHandle(targetProbs, nameof(targetProbs));
        IntPtr pRowMax = GetHipFusedBufferHandle(rowMaxOut, nameof(rowMaxOut));
        IntPtr pRowLse = GetHipFusedBufferHandle(rowShiftedLseOut, nameof(rowShiftedLseOut));
        IntPtr pRowLosses = GetHipFusedBufferHandle(rowLossesOut, nameof(rowLossesOut));
        IntPtr pRowActive = GetHipFusedBufferHandle(rowActiveOut, nameof(rowActiveOut));
        int r = rows;
        int c = cols;

        void** args = stackalloc void*[8];
        args[0] = &pLogits;
        args[1] = &pTarget;
        args[2] = &pRowMax;
        args[3] = &pRowLse;
        args[4] = &pRowLosses;
        args[5] = &pRowActive;
        args[6] = &r;
        args[7] = &c;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(cols);
        LaunchKernel(mod.LogSoftmaxCeFwd, (uint)rows, blockX, args);
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IFusedRowKernelBackend.TryFusedLogSoftmaxCrossEntropyBackward(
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
        CompiledHipGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded();
        if (mod is null)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(gradOut, 1, nameof(gradOut));
        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(targetProbs, total, nameof(targetProbs));
        GpuBufferCapacity.Require(rowMax, rows, nameof(rowMax));
        GpuBufferCapacity.Require(rowShiftedLse, rows, nameof(rowShiftedLse));
        GpuBufferCapacity.Require(gradLogits, total, nameof(gradLogits));

        IntPtr pGradOut = GetHipFusedBufferHandle(gradOut, nameof(gradOut));
        IntPtr pLogits = GetHipFusedBufferHandle(logits, nameof(logits));
        IntPtr pTarget = GetHipFusedBufferHandle(targetProbs, nameof(targetProbs));
        IntPtr pRowMax = GetHipFusedBufferHandle(rowMax, nameof(rowMax));
        IntPtr pRowLse = GetHipFusedBufferHandle(rowShiftedLse, nameof(rowShiftedLse));
        IntPtr pGradLogits = GetHipFusedBufferHandle(gradLogits, nameof(gradLogits));
        int r = rows;
        int c = cols;
        float sc = overallScale;

        void** args = stackalloc void*[9];
        args[0] = &pGradOut;
        args[1] = &pLogits;
        args[2] = &pTarget;
        args[3] = &pRowMax;
        args[4] = &pRowLse;
        args[5] = &pGradLogits;
        args[6] = &r;
        args[7] = &c;
        args[8] = &sc;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(cols);
        LaunchKernel(mod.LogSoftmaxCeBwd, (uint)rows, blockX, args);
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IDevicePredicatedMaskBackend.TryAccumulateFiniteFlag(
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
        CompiledHipGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded();
        if (mod is null)
            return false;

        GpuBufferCapacity.Require(data, count, nameof(data));
        IntPtr pData = GetHipFusedBufferHandle(data, nameof(data));
        IntPtr pFlag = GetHipFusedBufferHandle(isFiniteFlagInt32, nameof(isFiniteFlagInt32));
        int n = count;

        void** args = stackalloc void*[3];
        args[0] = &pData;
        args[1] = &pFlag;
        args[2] = &n;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipPointwiseBlockSize();
        uint gridX = (uint)Math.Min(4096L, Math.Max(1L, ((long)count + blockX - 1L) / blockX));
        LaunchKernel(mod.AccumFiniteFlag, gridX, blockX, args);
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IDevicePredicatedMaskBackend.TryComputePredicatedHaltingMask(
        IGpuBuffer haltingScores,
        IGpuBuffer activeMaskOut,
        int count,
        float threshold)
    {
        if (count <= 0)
            return false;
        CompiledHipGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded();
        if (mod is null)
            return false;

        GpuBufferCapacity.Require(haltingScores, count, nameof(haltingScores));
        GpuBufferCapacity.Require(activeMaskOut, count, nameof(activeMaskOut));

        IntPtr pScores = GetHipFusedBufferHandle(haltingScores, nameof(haltingScores));
        IntPtr pOut = GetHipFusedBufferHandle(activeMaskOut, nameof(activeMaskOut));
        int n = count;
        float th = threshold;

        void** args = stackalloc void*[4];
        args[0] = &pScores;
        args[1] = &pOut;
        args[2] = &n;
        args[3] = &th;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipPointwiseBlockSize();
        uint gridX = (uint)Math.Min(4096L, Math.Max(1L, ((long)count + blockX - 1L) / blockX));
        LaunchKernel(mod.HaltingMask, gridX, blockX, args);
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IDevicePredicatedMaskBackend.TryComputePredicatedTopKMask(
        IGpuBuffer scores,
        IGpuBuffer topKMaskOut,
        int rows,
        int cols,
        int k)
    {
        if (rows <= 0 || cols <= 0)
            return false;
        CompiledHipGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded();
        if (mod is null)
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(scores, total, nameof(scores));
        GpuBufferCapacity.Require(topKMaskOut, total, nameof(topKMaskOut));

        IntPtr pScores = GetHipFusedBufferHandle(scores, nameof(scores));
        IntPtr pOut = GetHipFusedBufferHandle(topKMaskOut, nameof(topKMaskOut));
        int r = rows;
        int c = cols;
        int kk = k;

        void** args = stackalloc void*[5];
        args[0] = &pScores;
        args[1] = &pOut;
        args[2] = &r;
        args[3] = &c;
        args[4] = &kk;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipPointwiseBlockSize();
        uint gridX = (uint)Math.Min(4096L, Math.Max(1L, ((long)rows + blockX - 1L) / blockX));
        LaunchKernel(mod.TopKMask, gridX, blockX, args);
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IDevicePredicatedMaskBackend.TryExecuteDeviceScalarAdamW(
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
        CompiledHipGeneratedFusedModule? mod = EnsureGeneratedFusedKernelsLoaded();
        if (mod is null)
            return false;

        GpuBufferCapacity.Require(param, count, nameof(param));
        GpuBufferCapacity.Require(grad, count, nameof(grad));
        GpuBufferCapacity.Require(expAvg, count, nameof(expAvg));
        GpuBufferCapacity.Require(expAvgSq, count, nameof(expAvgSq));
        GpuBufferCapacity.Require(scheduleScalars, 6, nameof(scheduleScalars));

        IntPtr pParam = GetHipFusedBufferHandle(param, nameof(param));
        IntPtr pGrad = GetHipFusedBufferHandle(grad, nameof(grad));
        IntPtr pM = GetHipFusedBufferHandle(expAvg, nameof(expAvg));
        IntPtr pV = GetHipFusedBufferHandle(expAvgSq, nameof(expAvgSq));
        IntPtr pSched = GetHipFusedBufferHandle(scheduleScalars, nameof(scheduleScalars));
        IntPtr pFlag = GetHipFusedBufferHandle(isFiniteFlagInt32, nameof(isFiniteFlagInt32));
        int n = count;
        float eps = epsilon;

        void** args = stackalloc void*[8];
        args[0] = &pParam;
        args[1] = &pGrad;
        args[2] = &pM;
        args[3] = &pV;
        args[4] = &pSched;
        args[5] = &pFlag;
        args[6] = &n;
        args[7] = &eps;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipPointwiseBlockSize();
        uint gridX = (uint)Math.Min(4096L, Math.Max(1L, ((long)count + blockX - 1L) / blockX));
        LaunchKernel(mod.DeviceScalarAdamW, gridX, blockX, args);
        return true;
    }

    private sealed class CompiledHipGeneratedFusedModule : IDisposable
    {
        private IntPtr _module;
        private IntPtr[]? _functions;

        internal CompiledHipGeneratedFusedModule(
            IntPtr module,
            IntPtr rmsNormResidual,
            IntPtr layerNormResidual,
            IntPtr biasActivationRow,
            IntPtr rotarySplitHalf,
            IntPtr rmsNormResidualRope,
            IntPtr logSoftmaxCeFwd,
            IntPtr logSoftmaxCeBwd,
            IntPtr accumFiniteFlag,
            IntPtr haltingMask,
            IntPtr topKMask,
            IntPtr deviceScalarAdamW,
            IntPtr[] functions)
        {
            _module = module;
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
            _functions = functions;
        }

        internal IntPtr RmsNormResidual { get; }
        internal IntPtr LayerNormResidual { get; }
        internal IntPtr BiasActivationRow { get; }
        internal IntPtr RotarySplitHalf { get; }
        internal IntPtr RmsNormResidualRope { get; }
        internal IntPtr LogSoftmaxCeFwd { get; }
        internal IntPtr LogSoftmaxCeBwd { get; }
        internal IntPtr AccumFiniteFlag { get; }
        internal IntPtr HaltingMask { get; }
        internal IntPtr TopKMask { get; }
        internal IntPtr DeviceScalarAdamW { get; }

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
            {
                HipNativeBindings.hipModuleUnload(mod);
            }
        }
    }
}
