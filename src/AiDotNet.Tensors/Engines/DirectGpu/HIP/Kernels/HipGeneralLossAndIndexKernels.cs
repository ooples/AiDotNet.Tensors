// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

/// <summary>
/// Fused soft-target softmax cross-entropy, mean-squared-error loss, class-index gather/scatter,
/// and float-ID embedding lookup/backward kernels for HIP.
/// Uses explicit 32-lane shared-memory reductions inside 256-thread blocks so the same source runs
/// deterministically on both wave32 (RDNA) and wave64 (CDNA) architectures without warp-size assumptions.
/// </summary>
internal static class HipGeneralLossAndIndexKernels
{
    public const int GroupSize = 256;

    public static string GetSource() => @"
#ifndef NAN
#define NAN __builtin_nanf("""")
#endif
#ifndef INFINITY
#define INFINITY __builtin_inff()
#endif

__device__ __forceinline__ int gli_float_to_index(float f, int bound)
{
    if (isnan(f) || f < -0.5f || f >= 2147483520.0f) return -1;
    int idx = (int)rintf(f);
    return (idx >= 0 && idx < bound) ? idx : -1;
}

__device__ __forceinline__ int gli_float_to_id_unbounded(float f)
{
    if (isnan(f) || f < -0.5f || f >= 2147483520.0f) return -1;
    return (int)rintf(f);
}

// Soft-target softmax cross-entropy, forward pass 1: 8 rows per 256-thread block (32 lanes per row).
extern ""C"" __global__ __launch_bounds__(256) void softmax_xent_rows(
    const float* __restrict__ logits, const float* __restrict__ target, float* __restrict__ rowStats, int rows, int cols)
{
    __shared__ float sm[256];
    int tid = (int)threadIdx.x;
    int grp = tid >> 5;
    int lane = tid & 31;
    int baseSlot = grp << 5;
    int totalGroups = (rows + 7) >> 3;

    for (int g = (int)blockIdx.x; g < totalGroups; g += (int)gridDim.x)
    {
        int row = (g << 3) + grp;
        bool active = row < rows;
        const float* z = active ? (logits + (long long)row * cols) : nullptr;
        const float* t = active ? (target + (long long)row * cols) : nullptr;

        float m = -INFINITY;
        if (active)
        {
            for (int c = lane; c < cols; c += 32) m = fmaxf(m, z[c]);
        }
        sm[tid] = m;
        __syncthreads();
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[tid] = fmaxf(sm[tid], sm[tid + o]);
            __syncthreads();
        }
        float rowMax = sm[baseSlot];
        __syncthreads();

        float s = 0.0f;
        if (active)
        {
            for (int c = lane; c < cols; c += 32) s += expf(z[c] - rowMax);
        }
        sm[tid] = s;
        __syncthreads();
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[tid] += sm[tid + o];
            __syncthreads();
        }
        float logS = logf(sm[baseSlot]);
        float invS = 1.0f / sm[baseSlot];
        __syncthreads();

        float tsum = 0.0f;
        float dot = 0.0f;
        float mass = 0.0f;
        if (active)
        {
            for (int c = lane; c < cols; c += 32)
            {
                float tv = t[c];
                tsum += tv;
                if (tv != 0.0f) dot += tv * ((z[c] - rowMax) - logS);
                mass += fabsf(tv);
            }
        }
        sm[tid] = tsum;
        __syncthreads();
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[tid] += sm[tid + o];
            __syncthreads();
        }
        float rowSum = sm[baseSlot];
        __syncthreads();

        sm[tid] = dot;
        __syncthreads();
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[tid] += sm[tid + o];
            __syncthreads();
        }
        float rowDot = sm[baseSlot];
        __syncthreads();

        sm[tid] = mass;
        __syncthreads();
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[tid] += sm[tid + o];
            __syncthreads();
        }
        float rowMass = sm[baseSlot];
        __syncthreads();

        if (active && lane == 0)
        {
            rowStats[row] = rowMax;
            rowStats[rows + row] = rowMass > 0.0f ? rowSum * invS : 0.0f;
            rowStats[2 * rows + row] = rowDot;
            rowStats[3 * rows + row] = rowMass > 0.0f ? 1.0f : 0.0f;
        }
    }
}

// Soft-target softmax cross-entropy, forward pass 2: single 256-thread block deterministic reduction.
extern ""C"" __global__ __launch_bounds__(256) void softmax_xent_total(
    const float* __restrict__ rowStats, float* __restrict__ loss, float* __restrict__ count, int rows)
{
    __shared__ float sd[256];
    __shared__ float ss[256];
    int tid = (int)threadIdx.x;
    float d = 0.0f;
    float s = 0.0f;
    for (int r = tid; r < rows; r += 256)
    {
        d += rowStats[2 * rows + r];
        s += rowStats[3 * rows + r];
    }
    sd[tid] = d;
    ss[tid] = s;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1)
    {
        if (tid < w)
        {
            sd[tid] += sd[tid + w];
            ss[tid] += ss[tid + w];
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        float cnt = fmaxf(ss[0], 1.0f);
        count[0] = cnt;
        loss[0] = -(sd[0] / cnt);
    }
}

// Soft-target softmax cross-entropy backward.
extern ""C"" __global__ __launch_bounds__(256) void softmax_xent_backward(
    const float* __restrict__ logits, const float* __restrict__ target, const float* __restrict__ rowStats,
    const float* __restrict__ count, const float* __restrict__ gradOut, float* __restrict__ gradLogits,
    int rows, int cols, int add)
{
    long long n = (long long)rows * cols;
    long long stride = (long long)gridDim.x * blockDim.x;
    float g = gradOut[0] / count[0];
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    {
        int row = (int)(i / cols);
        float w = rowStats[rows + row];
        float v = g * ((w != 0.0f ? expf(logits[i] - rowStats[row]) * w : 0.0f) - target[i]);
        gradLogits[i] = add != 0 ? gradLogits[i] + v : v;
    }
}

// Fused MSE loss forward: single 256-thread block deterministic reduction.
extern ""C"" __global__ __launch_bounds__(256) void mse_loss_mean(
    const float* __restrict__ p, const float* __restrict__ y, float* __restrict__ loss, int n)
{
    __shared__ float sm[256];
    int tid = (int)threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += 256)
    {
        float d = p[i] - y[i];
        sum += d * d;
    }
    sm[tid] = sum;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1)
    {
        if (tid < w) sm[tid] += sm[tid + w];
        __syncthreads();
    }
    if (tid == 0) loss[0] = sm[0] / (float)n;
}

// Fused MSE loss backward. dy may alias dp when hasDy == 0.
extern ""C"" __global__ __launch_bounds__(256) void mse_loss_backward_fused(
    const float* __restrict__ p, const float* __restrict__ y, const float* __restrict__ gradLoss,
    float* dp, float* dy, int n, int hasDy)
{
    float scale = 2.0f * gradLoss[0] / (float)n;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    {
        float g = scale * (p[i] - y[i]);
        dp[i] = g;
        if (hasDy != 0) dy[i] = -g;
    }
}

// Class-index gather: output[r] = values[r, round(cls[r])] or 0 when out-of-range/NaN.
extern ""C"" __global__ __launch_bounds__(256) void gather_class_values(
    const float* __restrict__ values, const float* __restrict__ cls, float* __restrict__ output, int rows, int numClasses)
{
    int stride = (int)(gridDim.x * blockDim.x);
    for (int r = (int)(blockIdx.x * blockDim.x + threadIdx.x); r < rows; r += stride)
    {
        int c = gli_float_to_index(cls[r], numClasses);
        output[r] = c >= 0 ? values[(long long)r * numClasses + c] : 0.0f;
    }
}

// Class-index scatter backward: grad[r, c] = gradOut[r] when c == round(cls[r]), else 0.
extern ""C"" __global__ __launch_bounds__(256) void scatter_class_grad(
    const float* __restrict__ gradOut, const float* __restrict__ cls, float* __restrict__ grad, int rows, int numClasses)
{
    long long total = (long long)rows * numClasses;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride)
    {
        int r = (int)(i / numClasses);
        int c = (int)(i - (long long)r * numClasses);
        int t = gli_float_to_index(cls[r], numClasses);
        grad[i] = (t == c) ? gradOut[r] : 0.0f;
    }
}

// Embedding forward from float token IDs.
extern ""C"" __global__ __launch_bounds__(256) void embedding_forward_float_ids(
    const float* __restrict__ ids, const float* __restrict__ table, float* __restrict__ output,
    int numIndices, int embeddingDim, int vocabSize)
{
    long long total = (long long)numIndices * embeddingDim;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride)
    {
        int row = (int)(i / embeddingDim);
        int d = (int)(i - (long long)row * embeddingDim);
        int id = gli_float_to_index(ids[row], vocabSize);
        output[i] = id >= 0 ? table[(long long)id * embeddingDim + d] : 0.0f;
    }
}

// Embedding backward from float token IDs (atomicAdd; gradTable pre-zeroed).
extern ""C"" __global__ __launch_bounds__(256) void embedding_backward_float_ids(
    const float* __restrict__ gradOutput, const float* __restrict__ ids, float* __restrict__ gradTable,
    int numIndices, int embeddingDim, int vocabSize)
{
    long long total = (long long)numIndices * embeddingDim;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride)
    {
        int row = (int)(i / embeddingDim);
        int d = (int)(i - (long long)row * embeddingDim);
        int id = gli_float_to_index(ids[row], vocabSize);
        if (id >= 0) atomicAdd(&gradTable[(long long)id * embeddingDim + d], gradOutput[i]);
    }
}

// Deterministic float-ID embedding backward, pass 1: bitonic-sort positions by (id, position) into
// perm = links + 2 * numIndices (sortSize = next power of two >= numIndices), then link each id's run.
// O(N log^2 N) rather than an all-pairs scan; positions are distinct, so the order is total and deterministic.
// Padding slots (pos >= numIndices) sort after every real slot.
__device__ __forceinline__ bool gli_sort_before(const float* __restrict__ ids, int a, int b, int numIndices)
{
    bool padA = a >= numIndices, padB = b >= numIndices;
    if (padA != padB) return padB;
    if (!padA)
    {
        int ia = gli_float_to_id_unbounded(ids[a]), ib = gli_float_to_id_unbounded(ids[b]);
        if (ia != ib) return ia < ib;
    }
    return a < b;
}

extern ""C"" __global__ __launch_bounds__(256) void embedding_float_ids_sort_init(
    int* __restrict__ links, int numIndices, int sortSize)
{
    int stride = (int)(gridDim.x * blockDim.x);
    int* perm = links + 2 * (long long)numIndices;
    for (int s = (int)(blockIdx.x * blockDim.x + threadIdx.x); s < sortSize; s += stride) perm[s] = s;
}

// One bitonic compare-exchange step (j, k); each pair is owned by its lower slot.
extern ""C"" __global__ __launch_bounds__(256) void embedding_float_ids_sort_step(
    const float* __restrict__ ids, int* __restrict__ links, int numIndices, int sortSize, int j, int k)
{
    int stride = (int)(gridDim.x * blockDim.x);
    int* perm = links + 2 * (long long)numIndices;
    for (int t = (int)(blockIdx.x * blockDim.x + threadIdx.x); t < sortSize; t += stride)
    {
        int partner = t ^ j;
        if (partner <= t) continue;
        int a = perm[t], b = perm[partner];
        bool swap = (t & k) == 0 ? gli_sort_before(ids, b, a, numIndices) : gli_sort_before(ids, a, b, numIndices);
        if (swap) { perm[t] = b; perm[partner] = a; }
    }
}

// links[i] = next position with i's id (or -1); links[numIndices + i] = 1 when i is the id's first position.
extern ""C"" __global__ __launch_bounds__(256) void embedding_float_ids_links_from_sorted(
    const float* __restrict__ ids, int* __restrict__ links, int numIndices)
{
    int stride = (int)(gridDim.x * blockDim.x);
    const int* perm = links + 2 * (long long)numIndices;
    for (int s = (int)(blockIdx.x * blockDim.x + threadIdx.x); s < numIndices; s += stride)
    {
        int i = perm[s];
        int id = gli_float_to_id_unbounded(ids[i]);
        links[i] = (s + 1 < numIndices && gli_float_to_id_unbounded(ids[perm[s + 1]]) == id) ? perm[s + 1] : -1;
        links[numIndices + i] = (s == 0 || gli_float_to_id_unbounded(ids[perm[s - 1]]) != id) ? 1 : 0;
    }
}

// Deterministic float-ID embedding backward, pass 2: sum each id's rows in ascending position order.
extern ""C"" __global__ __launch_bounds__(256) void embedding_backward_float_ids_det(
    const float* __restrict__ gradOutput, const float* __restrict__ ids, const int* __restrict__ links,
    float* __restrict__ gradTable, int numIndices, int embeddingDim, int vocabSize)
{
    long long total = (long long)numIndices * embeddingDim;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += stride)
    {
        int i = (int)(t / embeddingDim);
        int d = (int)(t - (long long)i * embeddingDim);
        if (links[numIndices + i] == 0) continue;
        int id = gli_float_to_index(ids[i], vocabSize);
        if (id < 0) continue;
        float sum = 0.0f;
        for (int j = i; j >= 0; j = links[j]) sum += gradOutput[(long long)j * embeddingDim + d];
        gradTable[(long long)id * embeddingDim + d] = sum;
    }
}
";

    public static string[] GetKernelNames() => new[]
    {
        "softmax_xent_rows",
        "softmax_xent_total",
        "softmax_xent_backward",
        "mse_loss_mean",
        "mse_loss_backward_fused",
        "gather_class_values",
        "scatter_class_grad",
        "embedding_forward_float_ids",
        "embedding_backward_float_ids",
        "embedding_float_ids_sort_init",
        "embedding_float_ids_sort_step",
        "embedding_float_ids_links_from_sorted",
        "embedding_backward_float_ids_det",
    };
}
