// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

/// <summary>
/// Fused soft-target softmax cross-entropy, mean-squared-error loss, class-index gather/scatter,
/// and float-ID embedding lookup/backward kernels for OpenCL 1.2+.
/// </summary>
internal static class OpenClGeneralLossAndIndexKernels
{
    public const int GroupSize = 256;

    public static string GetSource() => @"
inline int gli_float_to_index(float f, int bound)
{
    if (isnan(f) || f < -0.5f || f >= 2147483520.0f) return -1;
    int idx = (int)rint(f);
    return (idx >= 0 && idx < bound) ? idx : -1;
}

inline int gli_float_to_id_unbounded(float f)
{
    if (isnan(f) || f < -0.5f || f >= 2147483520.0f) return -1;
    return (int)rint(f);
}

inline void gli_atomic_add_float(volatile __global float* addr, float val)
{
    volatile __global unsigned int* uaddr = (volatile __global unsigned int*)addr;
    unsigned int oldBits = *uaddr;
    unsigned int assumed;
    do
    {
        assumed = oldBits;
        float updated = as_float(assumed) + val;
        oldBits = atomic_cmpxchg(uaddr, assumed, as_uint(updated));
    } while (oldBits != assumed);
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void softmax_xent_rows(
    __global const float* logits, __global const float* target, __global float* rowStats, int rows, int cols)
{
    __local float sm[256];
    int tid = (int)get_local_id(0);
    int grp = tid >> 5;
    int lane = tid & 31;
    int baseSlot = grp << 5;
    int totalGroups = (rows + 7) >> 3;
    int numGroups = (int)get_num_groups(0);

    for (int g = (int)get_group_id(0); g < totalGroups; g += numGroups)
    {
        int row = (g << 3) + grp;
        int active = row < rows ? 1 : 0;
        long rowOff = active != 0 ? (long)row * (long)cols : 0L;

        float m = -INFINITY;
        if (active != 0)
        {
            for (int c = lane; c < cols; c += 32) m = fmax(m, logits[rowOff + c]);
        }
        sm[tid] = m;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[tid] = fmax(sm[tid], sm[tid + o]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float rowMax = sm[baseSlot];
        barrier(CLK_LOCAL_MEM_FENCE);

        float s = 0.0f;
        if (active != 0)
        {
            for (int c = lane; c < cols; c += 32) s += exp(logits[rowOff + c] - rowMax);
        }
        sm[tid] = s;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[tid] += sm[tid + o];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float logS = log(sm[baseSlot]);
        float invS = 1.0f / sm[baseSlot];
        barrier(CLK_LOCAL_MEM_FENCE);

        float tsum = 0.0f;
        float dot = 0.0f;
        float mass = 0.0f;
        if (active != 0)
        {
            for (int c = lane; c < cols; c += 32)
            {
                float tv = target[rowOff + c];
                tsum += tv;
                if (tv != 0.0f) dot += tv * ((logits[rowOff + c] - rowMax) - logS);
                mass += fabs(tv);
            }
        }
        sm[tid] = tsum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[tid] += sm[tid + o];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float rowSum = sm[baseSlot];
        barrier(CLK_LOCAL_MEM_FENCE);

        sm[tid] = dot;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[tid] += sm[tid + o];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float rowDot = sm[baseSlot];
        barrier(CLK_LOCAL_MEM_FENCE);

        sm[tid] = mass;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[tid] += sm[tid + o];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float rowMass = sm[baseSlot];
        barrier(CLK_LOCAL_MEM_FENCE);

        if (active != 0 && lane == 0)
        {
            rowStats[row] = rowMax;
            rowStats[rows + row] = rowMass > 0.0f ? rowSum * invS : 0.0f;
            rowStats[2 * rows + row] = rowDot;
            rowStats[3 * rows + row] = rowMass > 0.0f ? 1.0f : 0.0f;
        }
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void softmax_xent_total(
    __global const float* rowStats, __global float* loss, __global float* count, int rows)
{
    __local float sd[256];
    __local float ss[256];
    int tid = (int)get_local_id(0);
    float d = 0.0f;
    float s = 0.0f;
    for (int r = tid; r < rows; r += 256)
    {
        d += rowStats[2 * rows + r];
        s += rowStats[3 * rows + r];
    }
    sd[tid] = d;
    ss[tid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int w = 128; w > 0; w >>= 1)
    {
        if (tid < w)
        {
            sd[tid] += sd[tid + w];
            ss[tid] += ss[tid + w];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0)
    {
        float cnt = fmax(ss[0], 1.0f);
        count[0] = cnt;
        loss[0] = -(sd[0] / cnt);
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void softmax_xent_backward(
    __global const float* logits, __global const float* target, __global const float* rowStats,
    __global const float* count, __global const float* gradOut, __global float* gradLogits,
    int rows, int cols, int add)
{
    long n = (long)rows * (long)cols;
    long stride = (long)get_global_size(0);
    float g = gradOut[0] / count[0];
    for (long i = (long)get_global_id(0); i < n; i += stride)
    {
        int row = (int)(i / (long)cols);
        float w = rowStats[rows + row];
        float v = g * ((w != 0.0f ? exp(logits[i] - rowStats[row]) * w : 0.0f) - target[i]);
        gradLogits[i] = add != 0 ? gradLogits[i] + v : v;
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void mse_loss_mean(
    __global const float* p, __global const float* y, __global float* loss, int n)
{
    __local float sm[256];
    int tid = (int)get_local_id(0);
    float sum = 0.0f;
    for (int i = tid; i < n; i += 256)
    {
        float d = p[i] - y[i];
        sum += d * d;
    }
    sm[tid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int w = 128; w > 0; w >>= 1)
    {
        if (tid < w) sm[tid] += sm[tid + w];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) loss[0] = sm[0] / (float)n;
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void mse_loss_backward_fused(
    __global const float* p, __global const float* y, __global const float* gradLoss,
    __global float* dp, __global float* dy, int n, int hasDy)
{
    float scale = 2.0f * gradLoss[0] / (float)n;
    long stride = (long)get_global_size(0);
    for (long i = (long)get_global_id(0); i < (long)n; i += stride)
    {
        float g = scale * (p[i] - y[i]);
        dp[i] = g;
        if (hasDy != 0) dy[i] = -g;
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void gather_class_values(
    __global const float* values, __global const float* cls, __global float* output, int rows, int numClasses)
{
    int stride = (int)get_global_size(0);
    for (int r = (int)get_global_id(0); r < rows; r += stride)
    {
        int c = gli_float_to_index(cls[r], numClasses);
        output[r] = c >= 0 ? values[(long)r * (long)numClasses + c] : 0.0f;
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void scatter_class_grad(
    __global const float* gradOut, __global const float* cls, __global float* grad, int rows, int numClasses)
{
    long total = (long)rows * (long)numClasses;
    long stride = (long)get_global_size(0);
    for (long i = (long)get_global_id(0); i < total; i += stride)
    {
        int r = (int)(i / (long)numClasses);
        int c = (int)(i - (long)r * (long)numClasses);
        int t = gli_float_to_index(cls[r], numClasses);
        grad[i] = (t == c) ? gradOut[r] : 0.0f;
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void embedding_forward_float_ids(
    __global const float* ids, __global const float* table, __global float* output,
    int numIndices, int embeddingDim, int vocabSize)
{
    long total = (long)numIndices * (long)embeddingDim;
    long stride = (long)get_global_size(0);
    for (long i = (long)get_global_id(0); i < total; i += stride)
    {
        int row = (int)(i / (long)embeddingDim);
        int d = (int)(i - (long)row * (long)embeddingDim);
        int id = gli_float_to_index(ids[row], vocabSize);
        output[i] = id >= 0 ? table[(long)id * (long)embeddingDim + d] : 0.0f;
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void embedding_backward_float_ids(
    __global const float* gradOutput, __global const float* ids, __global float* gradTable,
    int numIndices, int embeddingDim, int vocabSize)
{
    long total = (long)numIndices * (long)embeddingDim;
    long stride = (long)get_global_size(0);
    for (long i = (long)get_global_id(0); i < total; i += stride)
    {
        int row = (int)(i / (long)embeddingDim);
        int d = (int)(i - (long)row * (long)embeddingDim);
        int id = gli_float_to_index(ids[row], vocabSize);
        if (id >= 0) gli_atomic_add_float(&gradTable[(long)id * (long)embeddingDim + d], gradOutput[i]);
    }
}

// Deterministic float-ID embedding backward, pass 1: bitonic-sort positions by (id, position) into
// perm = links + 2 * numIndices (sortSize = next power of two >= numIndices), then link each id's run.
// O(N log^2 N) rather than an all-pairs scan; positions are distinct, so the order is total and deterministic.
// Padding slots (pos >= numIndices) sort after every real slot.
inline int gli_sort_before(__global const float* ids, int a, int b, int numIndices)
{
    int padA = a >= numIndices, padB = b >= numIndices;
    if (padA != padB) return padB;
    if (!padA)
    {
        int ia = gli_float_to_id_unbounded(ids[a]), ib = gli_float_to_id_unbounded(ids[b]);
        if (ia != ib) return ia < ib;
    }
    return a < b;
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void embedding_float_ids_sort_init(
    __global int* links, int numIndices, int sortSize)
{
    int stride = (int)get_global_size(0);
    __global int* perm = links + 2 * (long)numIndices;
    for (int s = (int)get_global_id(0); s < sortSize; s += stride) perm[s] = s;
}

// One bitonic compare-exchange step (j, k); each pair is owned by its lower slot.
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void embedding_float_ids_sort_step(
    __global const float* ids, __global int* links, int numIndices, int sortSize, int j, int k)
{
    int stride = (int)get_global_size(0);
    __global int* perm = links + 2 * (long)numIndices;
    for (int t = (int)get_global_id(0); t < sortSize; t += stride)
    {
        int partner = t ^ j;
        if (partner <= t) continue;
        int a = perm[t], b = perm[partner];
        int swap = (t & k) == 0 ? gli_sort_before(ids, b, a, numIndices) : gli_sort_before(ids, a, b, numIndices);
        if (swap) { perm[t] = b; perm[partner] = a; }
    }
}

// links[i] = next position with i's id (or -1); links[numIndices + i] = 1 when i is the id's first position.
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void embedding_float_ids_links_from_sorted(
    __global const float* ids, __global int* links, int numIndices)
{
    int stride = (int)get_global_size(0);
    __global const int* perm = links + 2 * (long)numIndices;
    for (int s = (int)get_global_id(0); s < numIndices; s += stride)
    {
        int i = perm[s];
        int id = gli_float_to_id_unbounded(ids[i]);
        links[i] = (s + 1 < numIndices && gli_float_to_id_unbounded(ids[perm[s + 1]]) == id) ? perm[s + 1] : -1;
        links[numIndices + i] = (s == 0 || gli_float_to_id_unbounded(ids[perm[s - 1]]) != id) ? 1 : 0;
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void embedding_backward_float_ids_det(
    __global const float* gradOutput, __global const float* ids, __global const int* links,
    __global float* gradTable, int numIndices, int embeddingDim, int vocabSize)
{
    long total = (long)numIndices * (long)embeddingDim;
    long stride = (long)get_global_size(0);
    for (long t = (long)get_global_id(0); t < total; t += stride)
    {
        int i = (int)(t / (long)embeddingDim);
        int d = (int)(t - (long)i * (long)embeddingDim);
        if (links[numIndices + i] == 0) continue;
        int id = gli_float_to_index(ids[i], vocabSize);
        if (id < 0) continue;
        float sum = 0.0f;
        for (int j = i; j >= 0; j = links[j]) sum += gradOutput[(long)j * (long)embeddingDim + d];
        gradTable[(long)id * (long)embeddingDim + d] = sum;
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
