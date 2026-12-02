// Copyright (c) CrowdTrainer LLC. All rights reserved.

using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// The masked row logsumexp on the device: <c>tail[r] = log(sum over j not in topIndices[r] of exp(x[r, j]))</c> for a
/// <c>[rows, cols]</c> float matrix and <c>[rows, K]</c> int column ids per row (any <c>K</c>; an id repeated or
/// outside <c>[0, cols)</c> excludes nothing extra), and its gradient. Nothing <c>[rows, cols]</c>-sized is allocated.
/// Implemented by every DirectGpu backend.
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
/// The masked row logsumexp kernels (<see cref="ITailLogSumExpBackend"/>) in each backend's language, all with the same
/// structure. One workgroup (at most <see cref="WorkgroupSize"/> threads, a power of two) per row, rows strided by the
/// grid. The row is walked in tiles of <see cref="TileColumns"/> columns: for each tile the workgroup clears a
/// <see cref="TileColumns"/>-bit mask in shared memory, scans all K ids in chunks of one id per thread and sets the bit
/// of every id inside the tile, then each thread folds its unmasked columns of the tile into a running (max, sum)
/// pair, an online logsumexp. The per-thread pairs are combined by a max reduction and a rescaled sum reduction, giving
/// <c>max + log(sum)</c>; a NaN anywhere in the unselected entries gives NaN, and an empty tail gives <c>-inf</c>.
/// The backward walks the same tiles and writes the gradient of every column. There is no limit on K: it costs
/// <c>ceil(cols / TileColumns) * ceil(K / threads)</c> id reads per thread and row.
/// </summary>
internal static class TailLogSumExpKernels
{
    internal const int WorkgroupSize = 256;

    /// <summary>Columns per tile: a 256-word bit mask in shared memory.</summary>
    internal const int TileColumns = 8192;

    internal const string ForwardName = "tail_logsumexp_fwd_f32";
    internal const string BackwardName = "tail_logsumexp_bwd_f32";

    private static string? s_CudaSource;
    private static string? s_OpenClSource;
    private static string? s_MetalSource;

    /// <summary>The CUDA dialect, compiled by NVRTC and (through HIP's compatibility layer) by HIPRTC.</summary>
    internal static string CudaSource => s_CudaSource ??= GeneratedKernelUtf8.Decode(@"
// Marks the ids of row `row` that fall in columns c0 to c0 + 8191 in the 256-word mask, after clearing it.
__device__ __forceinline__ void tail_lse_mark(const int* top_idx, unsigned int* s_mask, long long row, int k, int c0, int tid, int nt) {
    for (int w = tid; w < 256; w += nt) s_mask[w] = 0u;
    __syncthreads();
    for (int j = tid; j < k; j += nt) {
        int off = top_idx[row * k + j] - c0;
        if (off >= 0 && off < 8192) atomicOr(&s_mask[off >> 5], 1u << (off & 31));
    }
    __syncthreads();
}

__device__ __forceinline__ int tail_lse_marked(const unsigned int* s_mask, int off) {
    return (int)((s_mask[off >> 5] >> (off & 31)) & 1u);
}

__device__ __forceinline__ float tail_lse_max_nan(float a, float b) {
    if (a != a) return a;
    if (b != b) return b;
    return b > a ? b : a;
}

extern ""C"" __global__ void tail_logsumexp_fwd_f32(
    const float* x, const int* top_idx, float* tail, int rows, int cols, int k)
{
    __shared__ unsigned int s_mask[256];
    __shared__ float s_red[256];
    int tid = (int)threadIdx.x;
    int nt = (int)blockDim.x;
    float negInf = __uint_as_float(0xff800000u);
    float posInf = __uint_as_float(0x7f800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        const float* xr = x + (long long)row * cols;
        float m = negInf;
        float s = 0.0f;
        int saw_nan = 0;
        for (int c0 = 0; c0 < cols; c0 += 8192) {
            tail_lse_mark(top_idx, s_mask, (long long)row, k, c0, tid, nt);
            int width = cols - c0 < 8192 ? cols - c0 : 8192;
            for (int off = tid; off < width; off += nt) {
                if (tail_lse_marked(s_mask, off)) continue;
                float v = xr[c0 + off];
                if (v != v) { saw_nan = 1; continue; }
                if (v == negInf) continue;
                if (v > m) { s = s * expf(m - v) + 1.0f; m = v; }
                else if (m != posInf) s += expf(v - m);
            }
            __syncthreads();
        }
        if (saw_nan) m = __uint_as_float(0x7fc00000u);
        s_red[tid] = m;
        __syncthreads();
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] = tail_lse_max_nan(s_red[tid], s_red[tid + st]);
            __syncthreads();
        }
        float mx = s_red[0];
        __syncthreads();
        int finite = (mx == mx) && mx != negInf && mx != posInf;
        s_red[tid] = (finite && m != negInf) ? s * expf(m - mx) : 0.0f;
        __syncthreads();
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] += s_red[tid + st];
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
    __shared__ unsigned int s_mask[256];
    __shared__ float s_red[256];
    int tid = (int)threadIdx.x;
    int nt = (int)blockDim.x;
    float negInf = __uint_as_float(0xff800000u);
    float posInf = __uint_as_float(0x7f800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        const float* xr = x + (long long)row * cols;
        float* gr = grad_x + (long long)row * cols;
        // The forward's max and shifted sum again: where |max| dwarfs log(sum), max + log(sum) rounds to max and
        // exp(x - tail) would give every unselected class the whole mass.
        float m = negInf;
        float s = 0.0f;
        int saw_nan = 0;
        for (int c0 = 0; c0 < cols; c0 += 8192) {
            tail_lse_mark(top_idx, s_mask, (long long)row, k, c0, tid, nt);
            int width = cols - c0 < 8192 ? cols - c0 : 8192;
            for (int off = tid; off < width; off += nt) {
                if (tail_lse_marked(s_mask, off)) continue;
                float v = xr[c0 + off];
                if (v != v) { saw_nan = 1; continue; }
                if (v == negInf) continue;
                if (v > m) { s = s * expf(m - v) + 1.0f; m = v; }
                else if (m != posInf) s += expf(v - m);
            }
            __syncthreads();
        }
        if (saw_nan) m = __uint_as_float(0x7fc00000u);
        s_red[tid] = m;
        __syncthreads();
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] = tail_lse_max_nan(s_red[tid], s_red[tid + st]);
            __syncthreads();
        }
        float mx = s_red[0];
        __syncthreads();
        int finite = (mx == mx) && mx != negInf && mx != posInf;
        s_red[tid] = (finite && m != negInf) ? s * expf(m - mx) : 0.0f;
        __syncthreads();
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            __syncthreads();
        }
        float tail_sum = s_red[0];
        __syncthreads();
        float t = tail[row];
        float g = grad_tail[row];
        int none = t == negInf;
        for (int c0 = 0; c0 < cols; c0 += 8192) {
            tail_lse_mark(top_idx, s_mask, (long long)row, k, c0, tid, nt);
            int width = cols - c0 < 8192 ? cols - c0 : 8192;
            for (int off = tid; off < width; off += nt) {
                gr[c0 + off] = (none || tail_lse_marked(s_mask, off)) ? 0.0f : (finite ? g * (expf(xr[c0 + off] - mx) / tail_sum) : g * expf(xr[c0 + off] - t));
            }
            __syncthreads();
        }
    }
}
"u8);

    /// <summary>OpenCL C.</summary>
    internal static string OpenClSource => s_OpenClSource ??= GeneratedKernelUtf8.Decode(@"
inline void tail_lse_mark(__global const int* top_idx, __local volatile uint* s_mask, long row, int k, int c0, int tid, int nt) {
    for (int w = tid; w < 256; w += nt) s_mask[w] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = tid; j < k; j += nt) {
        int off = top_idx[row * k + j] - c0;
        if (off >= 0 && off < 8192) atomic_or(&s_mask[off >> 5], 1u << (off & 31));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

inline int tail_lse_marked(__local volatile uint* s_mask, int off) {
    return (int)((s_mask[off >> 5] >> (off & 31)) & 1u);
}

inline float tail_lse_max_nan(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return b > a ? b : a;
}

__kernel void tail_logsumexp_fwd_f32(
    __global const float* x, __global const int* top_idx, __global float* tail, int rows, int cols, int k)
{
    __local volatile uint s_mask[256];
    __local float s_red[256];
    int tid = (int)get_local_id(0);
    int nt = (int)get_local_size(0);
    float negInf = as_float(0xff800000u);
    float posInf = as_float(0x7f800000u);
    for (int row = (int)get_group_id(0); row < rows; row += (int)get_num_groups(0)) {
        __global const float* xr = x + (long)row * cols;
        float m = negInf;
        float s = 0.0f;
        int saw_nan = 0;
        for (int c0 = 0; c0 < cols; c0 += 8192) {
            tail_lse_mark(top_idx, s_mask, (long)row, k, c0, tid, nt);
            int width = cols - c0 < 8192 ? cols - c0 : 8192;
            for (int off = tid; off < width; off += nt) {
                if (tail_lse_marked(s_mask, off)) continue;
                float v = xr[c0 + off];
                if (isnan(v)) { saw_nan = 1; continue; }
                if (v == negInf) continue;
                if (v > m) { s = s * exp(m - v) + 1.0f; m = v; }
                else if (m != posInf) s += exp(v - m);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (saw_nan) m = as_float(0x7fc00000u);
        s_red[tid] = m;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] = tail_lse_max_nan(s_red[tid], s_red[tid + st]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float mx = s_red[0];
        barrier(CLK_LOCAL_MEM_FENCE);
        int finite = !isnan(mx) && !isinf(mx);
        s_red[tid] = (finite && m != negInf) ? s * exp(m - mx) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] += s_red[tid + st];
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
    __local volatile uint s_mask[256];
    __local float s_red[256];
    float negInf = as_float(0xff800000u);
    float posInf = as_float(0x7f800000u);
    int tid = (int)get_local_id(0);
    int nt = (int)get_local_size(0);
    for (int row = (int)get_group_id(0); row < rows; row += (int)get_num_groups(0)) {
        __global const float* xr = x + (long)row * cols;
        __global float* gr = grad_x + (long)row * cols;
        // The forward's max and shifted sum again: where |max| dwarfs log(sum), max + log(sum) rounds to max and
        // exp(x - tail) would give every unselected class the whole mass.
        float m = negInf;
        float s = 0.0f;
        int saw_nan = 0;
        for (int c0 = 0; c0 < cols; c0 += 8192) {
            tail_lse_mark(top_idx, s_mask, (long)row, k, c0, tid, nt);
            int width = cols - c0 < 8192 ? cols - c0 : 8192;
            for (int off = tid; off < width; off += nt) {
                if (tail_lse_marked(s_mask, off)) continue;
                float v = xr[c0 + off];
                if (isnan(v)) { saw_nan = 1; continue; }
                if (v == negInf) continue;
                if (v > m) { s = s * exp(m - v) + 1.0f; m = v; }
                else if (m != posInf) s += exp(v - m);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (saw_nan) m = as_float(0x7fc00000u);
        s_red[tid] = m;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] = tail_lse_max_nan(s_red[tid], s_red[tid + st]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float mx = s_red[0];
        barrier(CLK_LOCAL_MEM_FENCE);
        int finite = !isnan(mx) && !isinf(mx);
        s_red[tid] = (finite && m != negInf) ? s * exp(m - mx) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float tail_sum = s_red[0];
        barrier(CLK_LOCAL_MEM_FENCE);
        float t = tail[row];
        float g = grad_tail[row];
        int none = isinf(t) && t < 0.0f;
        for (int c0 = 0; c0 < cols; c0 += 8192) {
            tail_lse_mark(top_idx, s_mask, (long)row, k, c0, tid, nt);
            int width = cols - c0 < 8192 ? cols - c0 : 8192;
            for (int off = tid; off < width; off += nt) {
                gr[c0 + off] = (none || tail_lse_marked(s_mask, off)) ? 0.0f : (finite ? g * (exp(xr[c0 + off] - mx) / tail_sum) : g * exp(xr[c0 + off] - t));
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}
"u8);

    /// <summary>
    /// Metal Shading Language, appended to a source that includes metal_stdlib. Dispatched with at most
    /// <see cref="WorkgroupSize"/> threads per threadgroup.
    /// </summary>
    internal static string MetalSource => s_MetalSource ??= GeneratedKernelUtf8.Decode(@"
static inline void tail_lse_mark(device const int* top_idx, threadgroup atomic_uint* s_mask, long row, int k, int c0, int tid, int nt) {
    for (int w = tid; w < 256; w += nt) atomic_store_explicit(&s_mask[w], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = tid; j < k; j += nt) {
        int off = top_idx[row * k + j] - c0;
        if (off >= 0 && off < 8192) atomic_fetch_or_explicit(&s_mask[off >> 5], 1u << (off & 31), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline bool tail_lse_marked(threadgroup atomic_uint* s_mask, int off) {
    return ((atomic_load_explicit(&s_mask[off >> 5], memory_order_relaxed) >> (off & 31)) & 1u) != 0u;
}

static inline float tail_lse_max_nan(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return b > a ? b : a;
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
    threadgroup atomic_uint s_mask[256];
    threadgroup float s_red[256];
    int tid = (int)ltid;
    int nt = (int)lsize;
    float negInf = as_type<float>(0xff800000u);
    float posInf = as_type<float>(0x7f800000u);
    for (int row = (int)tg; row < rows; row += (int)ntg) {
        device const float* xr = x + (long)row * cols;
        float m = negInf;
        float s = 0.0f;
        bool saw_nan = false;
        for (int c0 = 0; c0 < cols; c0 += 8192) {
            tail_lse_mark(top_idx, s_mask, (long)row, k, c0, tid, nt);
            int width = min(cols - c0, 8192);
            for (int off = tid; off < width; off += nt) {
                if (tail_lse_marked(s_mask, off)) continue;
                float v = xr[c0 + off];
                if (isnan(v)) { saw_nan = true; continue; }
                if (v == negInf) continue;
                if (v > m) { s = s * precise::exp(m - v) + 1.0f; m = v; }
                else if (m != posInf) s += precise::exp(v - m);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (saw_nan) m = as_type<float>(0x7fc00000u);
        s_red[tid] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] = tail_lse_max_nan(s_red[tid], s_red[tid + st]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mx = s_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool finite = !isnan(mx) && !isinf(mx);
        s_red[tid] = (finite && m != negInf) ? s * precise::exp(m - mx) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] += s_red[tid + st];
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
    threadgroup atomic_uint s_mask[256];
    threadgroup float s_red[256];
    float negInf = as_type<float>(0xff800000u);
    float posInf = as_type<float>(0x7f800000u);
    int tid = (int)ltid;
    int nt = (int)lsize;
    for (int row = (int)tg; row < rows; row += (int)ntg) {
        device const float* xr = x + (long)row * cols;
        device float* gr = grad_x + (long)row * cols;
        // The forward's max and shifted sum again: where |max| dwarfs log(sum), max + log(sum) rounds to max and
        // exp(x - tail) would give every unselected class the whole mass.
        float m = negInf;
        float s = 0.0f;
        bool saw_nan = false;
        for (int c0 = 0; c0 < cols; c0 += 8192) {
            tail_lse_mark(top_idx, s_mask, (long)row, k, c0, tid, nt);
            int width = min(cols - c0, 8192);
            for (int off = tid; off < width; off += nt) {
                if (tail_lse_marked(s_mask, off)) continue;
                float v = xr[c0 + off];
                if (isnan(v)) { saw_nan = true; continue; }
                if (v == negInf) continue;
                if (v > m) { s = s * precise::exp(m - v) + 1.0f; m = v; }
                else if (m != posInf) s += precise::exp(v - m);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (saw_nan) m = as_type<float>(0x7fc00000u);
        s_red[tid] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] = tail_lse_max_nan(s_red[tid], s_red[tid + st]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mx = s_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool finite = !isnan(mx) && !isinf(mx);
        s_red[tid] = (finite && m != negInf) ? s * precise::exp(m - mx) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float tail_sum = s_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t = tail[row];
        float g = grad_tail[row];
        bool none = isinf(t) && t < 0.0f;
        for (int c0 = 0; c0 < cols; c0 += 8192) {
            tail_lse_mark(top_idx, s_mask, (long)row, k, c0, tid, nt);
            int width = min(cols - c0, 8192);
            for (int off = tid; off < width; off += nt) {
                gr[c0 + off] = (none || tail_lse_marked(s_mask, off)) ? 0.0f : (finite ? g * (precise::exp(xr[c0 + off] - mx) / tail_sum) : g * precise::exp(xr[c0 + off] - t));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"u8);
}
