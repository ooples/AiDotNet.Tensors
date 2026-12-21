// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

/// <summary>
/// Fused soft-target softmax cross-entropy, mean-squared-error loss, class-index gather/scatter,
/// and float-ID embedding lookup/backward kernels for Metal Shading Language.
/// </summary>
internal static class MetalGeneralLossAndIndexKernels
{
    public const int GroupSize = 256;

    public static string GetSource() => @"
#include <metal_stdlib>
using namespace metal;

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

inline void gli_atomic_add_float(device atomic_uint* addr, float val)
{
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    while (true)
    {
        uint desired = as_type<uint>(as_type<float>(expected) + val);
        if (atomic_compare_exchange_weak_explicit(addr, &expected, desired, memory_order_relaxed, memory_order_relaxed))
            break;
    }
}

kernel void softmax_xent_rows(
    device const float* logits [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device float* rowStats [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    constant int& cols [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]],
    uint numGroups [[threadgroups_per_grid]])
{
    threadgroup float sm[256];
    int itid = (int)tid;
    int grp = itid >> 5;
    int lane = itid & 31;
    int baseSlot = grp << 5;
    int totalGroups = (rows + 7) >> 3;
    float negInf = as_type<float>(0xff800000u);

    for (int g = (int)gid; g < totalGroups; g += (int)numGroups)
    {
        int row = (g << 3) + grp;
        bool active = row < rows;
        long rowOff = active ? (long)row * (long)cols : 0L;

        float m = negInf;
        if (active)
        {
            for (int c = lane; c < cols; c += 32) m = fmax(m, logits[rowOff + c]);
        }
        sm[itid] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[itid] = fmax(sm[itid], sm[itid + o]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float rowMax = sm[baseSlot];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s = 0.0f;
        if (active)
        {
            for (int c = lane; c < cols; c += 32) s += exp(logits[rowOff + c] - rowMax);
        }
        sm[itid] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[itid] += sm[itid + o];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float logS = log(sm[baseSlot]);
        float invS = 1.0f / sm[baseSlot];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tsum = 0.0f;
        float dot = 0.0f;
        float mass = 0.0f;
        if (active)
        {
            for (int c = lane; c < cols; c += 32)
            {
                float tv = target[rowOff + c];
                tsum += tv;
                if (tv != 0.0f) dot += tv * ((logits[rowOff + c] - rowMax) - logS);
                mass += fabs(tv);
            }
        }
        sm[itid] = tsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[itid] += sm[itid + o];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float rowSum = sm[baseSlot];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        sm[itid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[itid] += sm[itid + o];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float rowDot = sm[baseSlot];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        sm[itid] = mass;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int o = 16; o > 0; o >>= 1)
        {
            if (lane < o) sm[itid] += sm[itid + o];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float rowMass = sm[baseSlot];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active && lane == 0)
        {
            rowStats[row] = rowMax;
            rowStats[rows + row] = rowMass > 0.0f ? rowSum * invS : 0.0f;
            rowStats[2 * rows + row] = rowDot;
            rowStats[3 * rows + row] = rowMass > 0.0f ? 1.0f : 0.0f;
        }
    }
}

kernel void softmax_xent_total(
    device const float* rowStats [[buffer(0)]],
    device float* loss [[buffer(1)]],
    device float* count [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sd[256];
    threadgroup float ss[256];
    int itid = (int)tid;
    float d = 0.0f;
    float s = 0.0f;
    for (int r = itid; r < rows; r += 256)
    {
        d += rowStats[2 * rows + r];
        s += rowStats[3 * rows + r];
    }
    sd[itid] = d;
    ss[itid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int w = 128; w > 0; w >>= 1)
    {
        if (itid < w)
        {
            sd[itid] += sd[itid + w];
            ss[itid] += ss[itid + w];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (itid == 0)
    {
        float cnt = fmax(ss[0], 1.0f);
        count[0] = cnt;
        loss[0] = -(sd[0] / cnt);
    }
}

kernel void softmax_xent_backward(
    device const float* logits [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device const float* rowStats [[buffer(2)]],
    device const float* count [[buffer(3)]],
    device const float* gradOut [[buffer(4)]],
    device float* gradLogits [[buffer(5)]],
    constant int& rows [[buffer(6)]],
    constant int& cols [[buffer(7)]],
    constant int& add [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]])
{
    long n = (long)rows * (long)cols;
    long stride = (long)gridSize;
    float g = gradOut[0] / count[0];
    for (long i = (long)gid; i < n; i += stride)
    {
        int row = (int)(i / (long)cols);
        float w = rowStats[rows + row];
        float v = g * ((w != 0.0f ? exp(logits[i] - rowStats[row]) * w : 0.0f) - target[i]);
        gradLogits[i] = add != 0 ? gradLogits[i] + v : v;
    }
}

kernel void mse_loss_mean(
    device const float* p [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device float* loss [[buffer(2)]],
    constant int& n [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sm[256];
    int itid = (int)tid;
    float sum = 0.0f;
    for (int i = itid; i < n; i += 256)
    {
        float d = p[i] - y[i];
        sum += d * d;
    }
    sm[itid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int w = 128; w > 0; w >>= 1)
    {
        if (itid < w) sm[itid] += sm[itid + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (itid == 0) loss[0] = sm[0] / (float)n;
}

kernel void mse_loss_backward_fused(
    device const float* p [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* gradLoss [[buffer(2)]],
    device float* dp [[buffer(3)]],
    device float* dy [[buffer(4)]],
    constant int& n [[buffer(5)]],
    constant int& hasDy [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]])
{
    float scale = 2.0f * gradLoss[0] / (float)n;
    long stride = (long)gridSize;
    for (long i = (long)gid; i < (long)n; i += stride)
    {
        float g = scale * (p[i] - y[i]);
        dp[i] = g;
        if (hasDy != 0) dy[i] = -g;
    }
}

kernel void gather_class_values(
    device const float* values [[buffer(0)]],
    device const float* cls [[buffer(1)]],
    device float* outBuf [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    constant int& numClasses [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]])
{
    int stride = (int)gridSize;
    for (int r = (int)gid; r < rows; r += stride)
    {
        int c = gli_float_to_index(cls[r], numClasses);
        outBuf[r] = c >= 0 ? values[(long)r * (long)numClasses + c] : 0.0f;
    }
}

kernel void scatter_class_grad(
    device const float* gradOut [[buffer(0)]],
    device const float* cls [[buffer(1)]],
    device float* grad [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    constant int& numClasses [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]])
{
    long total = (long)rows * (long)numClasses;
    long stride = (long)gridSize;
    for (long i = (long)gid; i < total; i += stride)
    {
        int r = (int)(i / (long)numClasses);
        int c = (int)(i - (long)r * (long)numClasses);
        int t = gli_float_to_index(cls[r], numClasses);
        grad[i] = (t == c) ? gradOut[r] : 0.0f;
    }
}

kernel void embedding_forward_float_ids(
    device const float* ids [[buffer(0)]],
    device const float* table [[buffer(1)]],
    device float* outBuf [[buffer(2)]],
    constant int& numIndices [[buffer(3)]],
    constant int& embeddingDim [[buffer(4)]],
    constant int& vocabSize [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]])
{
    long total = (long)numIndices * (long)embeddingDim;
    long stride = (long)gridSize;
    for (long i = (long)gid; i < total; i += stride)
    {
        int row = (int)(i / (long)embeddingDim);
        int d = (int)(i - (long)row * (long)embeddingDim);
        int id = gli_float_to_index(ids[row], vocabSize);
        outBuf[i] = id >= 0 ? table[(long)id * (long)embeddingDim + d] : 0.0f;
    }
}

kernel void embedding_backward_float_ids(
    device const float* gradOutput [[buffer(0)]],
    device const float* ids [[buffer(1)]],
    device atomic_uint* gradTable [[buffer(2)]],
    constant int& numIndices [[buffer(3)]],
    constant int& embeddingDim [[buffer(4)]],
    constant int& vocabSize [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]])
{
    long total = (long)numIndices * (long)embeddingDim;
    long stride = (long)gridSize;
    for (long i = (long)gid; i < total; i += stride)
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
inline bool gli_sort_before(device const float* ids, int a, int b, int numIndices)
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

kernel void embedding_float_ids_sort_init(
    device int* links [[buffer(0)]],
    constant int& numIndices [[buffer(1)]],
    constant int& sortSize [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]])
{
    int stride = (int)gridSize;
    device int* perm = links + 2 * (long)numIndices;
    for (int s = (int)gid; s < sortSize; s += stride) perm[s] = s;
}

// One bitonic compare-exchange step (j, k); each pair is owned by its lower slot.
kernel void embedding_float_ids_sort_step(
    device const float* ids [[buffer(0)]],
    device int* links [[buffer(1)]],
    constant int& numIndices [[buffer(2)]],
    constant int& sortSize [[buffer(3)]],
    constant int& j [[buffer(4)]],
    constant int& k [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]])
{
    int stride = (int)gridSize;
    device int* perm = links + 2 * (long)numIndices;
    for (int t = (int)gid; t < sortSize; t += stride)
    {
        int partner = t ^ j;
        if (partner <= t) continue;
        int a = perm[t], b = perm[partner];
        bool swap = (t & k) == 0 ? gli_sort_before(ids, b, a, numIndices) : gli_sort_before(ids, a, b, numIndices);
        if (swap) { perm[t] = b; perm[partner] = a; }
    }
}

// links[i] = next position with i's id (or -1); links[numIndices + i] = 1 when i is the id's first position.
kernel void embedding_float_ids_links_from_sorted(
    device const float* ids [[buffer(0)]],
    device int* links [[buffer(1)]],
    constant int& numIndices [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]])
{
    int stride = (int)gridSize;
    device const int* perm = links + 2 * (long)numIndices;
    for (int s = (int)gid; s < numIndices; s += stride)
    {
        int i = perm[s];
        int id = gli_float_to_id_unbounded(ids[i]);
        links[i] = (s + 1 < numIndices && gli_float_to_id_unbounded(ids[perm[s + 1]]) == id) ? perm[s + 1] : -1;
        links[numIndices + i] = (s == 0 || gli_float_to_id_unbounded(ids[perm[s - 1]]) != id) ? 1 : 0;
    }
}

kernel void embedding_backward_float_ids_det(
    device const float* gradOutput [[buffer(0)]],
    device const float* ids [[buffer(1)]],
    device const int* links [[buffer(2)]],
    device float* gradTable [[buffer(3)]],
    constant int& numIndices [[buffer(4)]],
    constant int& embeddingDim [[buffer(5)]],
    constant int& vocabSize [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]])
{
    long total = (long)numIndices * (long)embeddingDim;
    long stride = (long)gridSize;
    for (long t = (long)gid; t < total; t += stride)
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
