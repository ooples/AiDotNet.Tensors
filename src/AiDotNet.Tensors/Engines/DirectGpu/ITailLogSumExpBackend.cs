// Copyright (c) CrowdTrainer LLC. All rights reserved.

using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// The masked row logsumexp on the device: <c>tail[r] = log(sum over j not in topIndices[r] of exp(x[r, j]))</c> for a
/// <c>[rows, cols]</c> float matrix and <c>[rows, K]</c> int column ids per row, in <c>[0, cols)</c> (a repeated id counts once; <c>K</c> at most
/// <see cref="KnowledgeDistillationKernelLimits.MaxFusedTopK"/>), and its gradient. One workgroup per row sorts the
/// row's ids into shared memory, then streams over the row twice (max, then the shifted sum), skipping the ids by binary
/// search; nothing <c>[rows, cols]</c>-sized is allocated. Implemented by every DirectGpu backend.
/// </summary>
internal interface ITailLogSumExpBackend
{
    /// <summary>Writes <c>tail[r]</c> for every row; false, launching nothing, when the backend cannot run it.</summary>
    bool TryTailLogSumExpForward(IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, int rows, int cols, int k);

    /// <summary>
    /// Writes <c>gradX[r, j] = gradTail[r] * exp(x[r, j] - tail[r])</c> off the row's ids and 0 on them (and 0 for a
    /// row whose tail is <c>-inf</c>); false, launching nothing, when the backend cannot run it.
    /// </summary>
    bool TryTailLogSumExpBackward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, IGpuBuffer gradTail, IGpuBuffer gradX, int rows, int cols, int k);
}

/// <summary>
/// The masked row logsumexp kernels (<see cref="ITailLogSumExpBackend"/>) in each backend's language. Every variant runs
/// one workgroup of <see cref="WorkgroupSize"/> threads per row (rows strided by the grid), with the same arithmetic:
/// a NaN-propagating max over the unselected entries, then <c>max + log(sum exp(x - max))</c>.
/// </summary>
internal static class TailLogSumExpKernels
{
    internal const int WorkgroupSize = 256;

    internal const string ForwardName = "tail_logsumexp_fwd_f32";
    internal const string BackwardName = "tail_logsumexp_bwd_f32";

    private static string? s_CudaSource;
    private static string? s_OpenClSource;
    private static string? s_MetalSource;

    /// <summary>The CUDA dialect, compiled by NVRTC and (through HIP's compatibility layer) by HIPRTC.</summary>
    internal static string CudaSource => s_CudaSource ??= GeneratedKernelUtf8.Decode(@"
__device__ __forceinline__ int tail_lse_in_set(const int* s_ids, int k, int j) {
    int lo = 0, hi = k;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (s_ids[mid] < j) lo = mid + 1; else hi = mid; }
    return lo < k && s_ids[lo] == j;
}

__device__ __forceinline__ float tail_lse_max_nan(float a, float b) {
    if (a != a) return a;
    if (b != b) return b;
    return b > a ? b : a;
}

__device__ __forceinline__ void tail_lse_sort_ids(const int* top_idx, int* s_ids, int row, int k, int tid, int nt) {
    for (int j = tid; j < k; j += nt) {
        int id = top_idx[(long long)row * k + j];
        int rank = 0;
        for (int m = 0; m < k; m++) { int o = top_idx[(long long)row * k + m]; rank += (o < id || (o == id && m < j)) ? 1 : 0; }
        s_ids[rank] = id;
    }
}

extern ""C"" __global__ void tail_logsumexp_fwd_f32(
    const float* x, const int* top_idx, float* tail, int rows, int cols, int k)
{
    __shared__ int s_ids[256];
    __shared__ float s_red[256];
    int tid = (int)threadIdx.x;
    int nt = (int)blockDim.x;
    float negInf = __uint_as_float(0xff800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        tail_lse_sort_ids(top_idx, s_ids, row, k, tid, nt);
        __syncthreads();
        const float* xr = x + (long long)row * cols;
        float m = negInf;
        for (int j = tid; j < cols; j += nt) {
            if (tail_lse_in_set(s_ids, k, j)) continue;
            m = tail_lse_max_nan(m, xr[j]);
        }
        s_red[tid] = m;
        __syncthreads();
        for (int s = nt >> 1; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] = tail_lse_max_nan(s_red[tid], s_red[tid + s]);
            __syncthreads();
        }
        float mx = s_red[0];
        __syncthreads();
        float acc = 0.0f;
        int finite = (mx == mx) && mx != negInf && mx != -negInf;
        if (finite) {
            for (int j = tid; j < cols; j += nt) {
                if (tail_lse_in_set(s_ids, k, j)) continue;
                acc += expf(xr[j] - mx);
            }
        }
        s_red[tid] = acc;
        __syncthreads();
        for (int s = nt >> 1; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        if (tid == 0) tail[row] = finite ? mx + logf(s_red[0]) : mx;
        __syncthreads();
    }
}

extern ""C"" __global__ void tail_logsumexp_bwd_f32(
    const float* x, const int* top_idx, const float* tail, const float* grad_tail, float* grad_x,
    int rows, int cols, int k)
{
    __shared__ int s_ids[256];
    int tid = (int)threadIdx.x;
    int nt = (int)blockDim.x;
    float negInf = __uint_as_float(0xff800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        tail_lse_sort_ids(top_idx, s_ids, row, k, tid, nt);
        __syncthreads();
        const float* xr = x + (long long)row * cols;
        float* gr = grad_x + (long long)row * cols;
        float t = tail[row];
        float g = grad_tail[row];
        int none = t == negInf;
        for (int j = tid; j < cols; j += nt) {
            gr[j] = (none || tail_lse_in_set(s_ids, k, j)) ? 0.0f : g * expf(xr[j] - t);
        }
        __syncthreads();
    }
}
"u8);

    /// <summary>OpenCL C.</summary>
    internal static string OpenClSource => s_OpenClSource ??= GeneratedKernelUtf8.Decode(@"
inline int tail_lse_in_set(__local const int* s_ids, int k, int j) {
    int lo = 0, hi = k;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (s_ids[mid] < j) lo = mid + 1; else hi = mid; }
    return lo < k && s_ids[lo] == j;
}

inline float tail_lse_max_nan(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return b > a ? b : a;
}

inline void tail_lse_sort_ids(__global const int* top_idx, __local int* s_ids, int row, int k, int tid, int nt) {
    for (int j = tid; j < k; j += nt) {
        int id = top_idx[(long)row * k + j];
        int rank = 0;
        for (int m = 0; m < k; m++) { int o = top_idx[(long)row * k + m]; rank += (o < id || (o == id && m < j)) ? 1 : 0; }
        s_ids[rank] = id;
    }
}

__kernel void tail_logsumexp_fwd_f32(
    __global const float* x, __global const int* top_idx, __global float* tail, int rows, int cols, int k)
{
    __local int s_ids[256];
    __local float s_red[256];
    int tid = (int)get_local_id(0);
    int nt = (int)get_local_size(0);
    float negInf = as_float(0xff800000u);
    for (int row = (int)get_group_id(0); row < rows; row += (int)get_num_groups(0)) {
        tail_lse_sort_ids(top_idx, s_ids, row, k, tid, nt);
        barrier(CLK_LOCAL_MEM_FENCE);
        __global const float* xr = x + (long)row * cols;
        float m = negInf;
        for (int j = tid; j < cols; j += nt) {
            if (tail_lse_in_set(s_ids, k, j)) continue;
            m = tail_lse_max_nan(m, xr[j]);
        }
        s_red[tid] = m;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = nt >> 1; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] = tail_lse_max_nan(s_red[tid], s_red[tid + s]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float mx = s_red[0];
        barrier(CLK_LOCAL_MEM_FENCE);
        float acc = 0.0f;
        int finite = !isnan(mx) && !isinf(mx);
        if (finite) {
            for (int j = tid; j < cols; j += nt) {
                if (tail_lse_in_set(s_ids, k, j)) continue;
                acc += exp(xr[j] - mx);
            }
        }
        s_red[tid] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = nt >> 1; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid == 0) tail[row] = finite ? mx + log(s_red[0]) : mx;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void tail_logsumexp_bwd_f32(
    __global const float* x, __global const int* top_idx, __global const float* tail, __global const float* grad_tail,
    __global float* grad_x, int rows, int cols, int k)
{
    __local int s_ids[256];
    int tid = (int)get_local_id(0);
    int nt = (int)get_local_size(0);
    for (int row = (int)get_group_id(0); row < rows; row += (int)get_num_groups(0)) {
        tail_lse_sort_ids(top_idx, s_ids, row, k, tid, nt);
        barrier(CLK_LOCAL_MEM_FENCE);
        __global const float* xr = x + (long)row * cols;
        __global float* gr = grad_x + (long)row * cols;
        float t = tail[row];
        float g = grad_tail[row];
        int none = isinf(t) && t < 0.0f;
        for (int j = tid; j < cols; j += nt) {
            gr[j] = (none || tail_lse_in_set(s_ids, k, j)) ? 0.0f : g * exp(xr[j] - t);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
"u8);

    /// <summary>Metal Shading Language, appended to a source that includes metal_stdlib. Dispatched with <see cref="WorkgroupSize"/> threads per threadgroup.</summary>
    internal static string MetalSource => s_MetalSource ??= GeneratedKernelUtf8.Decode(@"
static inline int tail_lse_in_set(threadgroup const int* s_ids, int k, int j) {
    int lo = 0, hi = k;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (s_ids[mid] < j) lo = mid + 1; else hi = mid; }
    return (lo < k && s_ids[lo] == j) ? 1 : 0;
}

static inline float tail_lse_max_nan(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return b > a ? b : a;
}

static inline void tail_lse_sort_ids(device const int* top_idx, threadgroup int* s_ids, int row, int k, int tid, int nt) {
    for (int j = tid; j < k; j += nt) {
        int id = top_idx[(long)row * k + j];
        int rank = 0;
        for (int m = 0; m < k; m++) { int o = top_idx[(long)row * k + m]; rank += (o < id || (o == id && m < j)) ? 1 : 0; }
        s_ids[rank] = id;
    }
}

kernel void tail_logsumexp_fwd_f32(
    device const float* x [[buffer(0)]],
    device const int* top_idx [[buffer(1)]],
    device float* tail [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    constant int& cols [[buffer(4)]],
    constant int& k [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]],
    uint ltid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]])
{
    threadgroup int s_ids[256];
    threadgroup float s_red[256];
    int tid = (int)ltid;
    int nt = (int)lsize;
    float negInf = as_type<float>(0xff800000u);
    for (int row = (int)tg; row < rows; row += (int)ntg) {
        tail_lse_sort_ids(top_idx, s_ids, row, k, tid, nt);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float* xr = x + (long)row * cols;
        float m = negInf;
        for (int j = tid; j < cols; j += nt) {
            if (tail_lse_in_set(s_ids, k, j)) continue;
            m = tail_lse_max_nan(m, xr[j]);
        }
        s_red[tid] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s = nt >> 1; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] = tail_lse_max_nan(s_red[tid], s_red[tid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mx = s_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float acc = 0.0f;
        bool finite = !isnan(mx) && !isinf(mx);
        if (finite) {
            for (int j = tid; j < cols; j += nt) {
                if (tail_lse_in_set(s_ids, k, j)) continue;
                acc += precise::exp(xr[j] - mx);
            }
        }
        s_red[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s = nt >> 1; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) tail[row] = finite ? mx + precise::log(s_red[0]) : mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void tail_logsumexp_bwd_f32(
    device const float* x [[buffer(0)]],
    device const int* top_idx [[buffer(1)]],
    device const float* tail [[buffer(2)]],
    device const float* grad_tail [[buffer(3)]],
    device float* grad_x [[buffer(4)]],
    constant int& rows [[buffer(5)]],
    constant int& cols [[buffer(6)]],
    constant int& k [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]],
    uint ltid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]])
{
    threadgroup int s_ids[256];
    int tid = (int)ltid;
    int nt = (int)lsize;
    for (int row = (int)tg; row < rows; row += (int)ntg) {
        tail_lse_sort_ids(top_idx, s_ids, row, k, tid, nt);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float* xr = x + (long)row * cols;
        device float* gr = grad_x + (long)row * cols;
        float t = tail[row];
        float g = grad_tail[row];
        bool none = isinf(t) && t < 0.0f;
        for (int j = tid; j < cols; j += nt) {
            gr[j] = (none || tail_lse_in_set(s_ids, k, j)) ? 0.0f : g * precise::exp(xr[j] - t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"u8);
}
