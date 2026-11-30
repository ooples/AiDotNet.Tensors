// Copyright (c) CrowdTrainer LLC. All rights reserved.
// OpenCL kernels for the fused Gated Linear Attention (GLA) sequence scan (issue ooples/AiDotNet#1464).
// Mirrors CpuEngine.GlaScan.cs / HipGlaKernels exactly:
//   S_t[di,ki] = g_t * S_{t-1}[di,ki] + V_t[di] * K_t[ki]
//   O_t[di]    = sum_ki S_t[di,ki] * Q_t[ki]
// One work-item owns (batch b, head h, value-row di), carrying that state row across time.

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

/// <summary>
/// OpenCL kernels for the fused GLA scan (forward + BPTT backward).
/// </summary>
internal static class GlaKernels
{
    public const int MaxHeadDim = 256;

    /// <summary>gla_scan_backward_slices: work-group size and the most key columns one work group (slice) owns. 16
    /// columns keep the __local tile ([256][17] floats) plus the partials near 20 KB, under OpenCL's 32 KB minimum.</summary>
    internal const int SliceThreads = 256;
    internal const int SliceColumns = 16;

    /// <summary>The column-slice count gla_scan_backward_slices splits a head's state into.</summary>
    internal static int SliceCount(int headDim) => (headDim + SliceColumns - 1) / SliceColumns;

    public static string GetSource()
    {
        return "#define GLA_SL_THREADS " + SliceThreads + "\n"
            + "#define GLA_SL_CW " + SliceColumns + "\n"
            + "#define GLA_SL_W " + (SliceThreads / SliceColumns) + "\n"
            + "#define GLA_SL_EPT " + (MaxHeadDim * SliceColumns / SliceThreads) + "\n"
            + @"
#define GLA_MAX_HEADDIM 256

__kernel void gla_scan_forward(
    __global const float* Q, __global const float* K, __global const float* V, __global const float* G,
    __global float* output,
    int batch, int seqLen, int modelDim, int numHeads, int headDim)
{
    int gid = get_global_id(0);
    int total = batch * numHeads * headDim;
    if (gid >= total) return;

    int di = gid % headDim;
    int h  = (gid / headDim) % numHeads;
    int b  = gid / (headDim * numHeads);
    int hOff = h * headDim;

    float Srow[GLA_MAX_HEADDIM];
    for (int ki = 0; ki < headDim; ki++) Srow[ki] = 0.0f;

    for (int t = 0; t < seqLen; t++) {
        int baseOff = (b * seqLen + t) * modelDim + hOff;
        float g  = G[(b * seqLen + t) * numHeads + h];
        float vd = V[baseOff + di];
        float o  = 0.0f;
        for (int ki = 0; ki < headDim; ki++) {
            float s = g * Srow[ki] + vd * K[baseOff + ki];
            Srow[ki] = s;
            o += s * Q[baseOff + ki];
        }
        output[baseOff + di] = o;
    }
}

// Checkpointed BPTT backward over column slices (the CUDA/HIP gla_scan_backward_slices with __local reductions).
// Each (batch, head) state is split by key column into nSlices slices of at most GLA_SL_CW columns; one
// GLA_SL_THREADS work group per (batch, head, slice): lane c = lid % GLA_SL_CW owns column slice*sw + c and row group
// w = lid / GLA_SL_CW owns rows di = w + j*GLA_SL_W, in private registers. The recurrence is elementwise in the state,
// so a slice's forward pass, checkpoints (Ckpt, the state entering each chunk of `chunk` steps) and chunk recompute
// (Scratch) need nothing from other slices. Per position the reductions run in a fixed order through local memory:
// dQ/dK sum a column over the row groups, dV sums a row over the slice's columns, dG sums everything. dQ/dK are
// complete within a slice and stored directly; dV and dG get one partial per slice (dVpart/dGpart, slice-major),
// which gla_scan_backward_reduce_slices adds in slice order; with one slice the partials are dV and dG themselves.
// No atomics (the CAS float-add kernel it replaces serialized every row of a head on the same dQ[ki]/dK[ki]): the
// result is deterministic, and every output element is stored, so nothing needs zero-filling.
__kernel __attribute__((reqd_work_group_size(GLA_SL_THREADS, 1, 1))) void gla_scan_backward_slices(
    __global const float* dOut, __global const float* Q, __global const float* K,
    __global const float* V, __global const float* G,
    __global float* Ckpt, __global float* Scratch,
    __global float* dQ, __global float* dK, __global float* dVpart, __global float* dGpart,
    int batch, int seqLen, int modelDim, int numHeads, int headDim, int chunk, int nSlices)
{
    __local float red[3 * GLA_SL_THREADS];
    __local float gsum[GLA_SL_CW];
    __local float tile[GLA_MAX_HEADDIM * (GLA_SL_CW + 1)];

    long bh = (long)get_group_id(0) / nSlices;
    int slice = (int)(get_group_id(0) % nSlices);
    if (bh >= (long)batch * numHeads) return;
    int b = (int)(bh / numHeads), h = (int)(bh % numHeads);
    int tid = (int)get_local_id(0);
    int c = tid % GLA_SL_CW, w = tid / GLA_SL_CW;
    int sw = (headDim + nSlices - 1) / nSlices;
    int k0 = slice * sw;
    int cols = min(sw, headDim - k0);
    int ki = k0 + c;
    bool own = c < cols;
    int hOff = h * headDim;
    long hh = (long)headDim * headDim;
    int nChunks = (seqLen + chunk - 1) / chunk;
    long nV = (long)batch * seqLen * modelDim;
    long nG = (long)batch * seqLen * numHeads;

    float S[GLA_SL_EPT], dS[GLA_SL_EPT];
    for (int j = 0; j < GLA_SL_EPT; j++) { S[j] = 0.0f; dS[j] = 0.0f; }

    // Pass 1: forward scan of this slice, saving S_{t0-1} at every chunk start.
    if (own) {
        for (int t = 0; t < seqLen; t++) {
            int baseOff = (b * seqLen + t) * modelDim + hOff;
            float g = G[(b * seqLen + t) * numHeads + h];
            float kk = K[baseOff + ki];
            bool save = (t % chunk) == 0;
            long ck = (bh * nChunks + t / chunk) * hh + ki;
            for (int j = 0; j < GLA_SL_EPT; j++) {
                int di = w + j * GLA_SL_W;
                if (di >= headDim) break;
                if (save) Ckpt[ck + (long)di * headDim] = S[j];
                S[j] = g * S[j] + V[baseOff + di] * kk;
            }
        }
    }

    // Pass 2: chunks in reverse; recompute the chunk's states into Scratch, then BPTT over it.
    for (int cn = nChunks - 1; cn >= 0; cn--) {
        int t0 = cn * chunk;
        int t1 = min(seqLen, t0 + chunk);
        long ck = (bh * nChunks + cn) * hh + ki;
        if (own) {
            for (int j = 0; j < GLA_SL_EPT; j++) {
                int di = w + j * GLA_SL_W;
                if (di >= headDim) break;
                S[j] = Ckpt[ck + (long)di * headDim];
            }
            // Scratch row t - t0 holds S_t for t < t1 - 1; S_{t1-1} stays in registers.
            for (int t = t0; t < t1; t++) {
                int baseOff = (b * seqLen + t) * modelDim + hOff;
                float g = G[(b * seqLen + t) * numHeads + h];
                float kk = K[baseOff + ki];
                bool keep = t + 1 < t1;
                long sc = (bh * chunk + (t - t0)) * hh + ki;
                for (int j = 0; j < GLA_SL_EPT; j++) {
                    int di = w + j * GLA_SL_W;
                    if (di >= headDim) break;
                    S[j] = g * S[j] + V[baseOff + di] * kk;
                    if (keep) Scratch[sc + (long)di * headDim] = S[j];
                }
            }
        }
        for (int t = t1 - 1; t >= t0; t--) {
            int baseOff = (b * seqLen + t) * modelDim + hOff;
            int gOff = (b * seqLen + t) * numHeads + h;
            float dq = 0.0f, dk = 0.0f, pg = 0.0f;
            if (own) {
                float g = G[gOff];
                float qk = Q[baseOff + ki], kk = K[baseOff + ki];
                // S_{t-1}: the previous scratch row inside the chunk, else the chunk's checkpoint; it is S_t for t-1.
                __global const float* prev = (t > t0) ? Scratch + (bh * chunk + (t - 1 - t0)) * hh + ki : Ckpt + ck;
                for (int j = 0; j < GLA_SL_EPT; j++) {
                    int di = w + j * GLA_SL_W;
                    if (di >= headDim) break;
                    float dO = dOut[baseOff + di];
                    float vd = V[baseOff + di];
                    dq += dO * S[j];                          // dQ[ki] = sum_di dOut[di] S_t[di][ki]
                    float d = dS[j] + dO * qk;                // dS_t = g_{t+1} dS_{t+1} + dOut_t q_t^T
                    float sp = prev[(long)di * headDim];
                    pg += d * sp;                             // dG = sum dS_t . S_{t-1}
                    dk += d * vd;                             // dK[ki] = sum_di dS_t[di][ki] v[di]
                    tile[di * (GLA_SL_CW + 1) + c] = d * kk;  // dV[di] = sum_ki dS_t[di][ki] k[ki]
                    S[j] = sp;
                    dS[j] = d * g;
                }
            }
            red[tid] = dq;
            red[GLA_SL_THREADS + tid] = dk;
            red[2 * GLA_SL_THREADS + tid] = pg;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (tid < GLA_SL_CW) {
                float aq = 0.0f, ak = 0.0f, ag = 0.0f;
                for (int r = 0; r < GLA_SL_W; r++) {
                    aq += red[r * GLA_SL_CW + tid];
                    ak += red[GLA_SL_THREADS + r * GLA_SL_CW + tid];
                    ag += red[2 * GLA_SL_THREADS + r * GLA_SL_CW + tid];
                }
                if (tid < cols) { dQ[baseOff + k0 + tid] = aq; dK[baseOff + k0 + tid] = ak; }
                gsum[tid] = ag;
            }
            for (int r = tid; r < headDim; r += GLA_SL_THREADS) {
                float acc = 0.0f;
                for (int cc = 0; cc < cols; cc++) acc += tile[r * (GLA_SL_CW + 1) + cc];
                dVpart[slice * nV + baseOff + r] = acc;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (tid == 0) {
                float acc = 0.0f;
                for (int cc = 0; cc < GLA_SL_CW; cc++) acc += gsum[cc];
                dGpart[slice * nG + gOff] = acc;
            }
        }
    }
}

// Adds the per-slice dV / dG partials of gla_scan_backward_slices in slice order (deterministic).
__kernel void gla_scan_backward_reduce_slices(
    __global const float* dVpart, __global const float* dGpart, __global float* dV, __global float* dG,
    int nV, int nG, int nSlices)
{
    long i = (long)get_global_id(0);
    if (i < nV) {
        float acc = 0.0f;
        for (int s = 0; s < nSlices; s++) acc += dVpart[(long)s * nV + i];
        dV[i] = acc;
    } else if (i < (long)nV + nG) {
        long j = i - nV;
        float acc = 0.0f;
        for (int s = 0; s < nSlices; s++) acc += dGpart[(long)s * nG + j];
        dG[j] = acc;
    }
}

// Channels-last causal depthwise conv (ICausalDepthwiseConvBackend): x, y, dy, dx are [rows, seqLen, C]; w, dw are
// [K, C]; tap j reads j steps back. Every output element is written; no atomics, so all three are deterministic.
__kernel void causal_dwconv1d_forward(
    __global const float* x, __global const float* w, __global float* y,
    int rows, int seqLen, int channels, int taps)
{
    long idx = get_global_id(0);
    long total = (long)rows * seqLen * channels;
    if (idx >= total) return;
    int c = (int)(idx % channels);
    int t = (int)((idx / channels) % seqLen);
    int maxJ = min(taps - 1, t);
    float acc = 0.0f;
    for (int j = 0; j <= maxJ; j++) acc += w[j * channels + c] * x[idx - (long)j * channels];
    y[idx] = acc;
}

__kernel void causal_dwconv1d_backward_input(
    __global const float* dy, __global const float* w, __global float* dx,
    int rows, int seqLen, int channels, int taps)
{
    long idx = get_global_id(0);
    long total = (long)rows * seqLen * channels;
    if (idx >= total) return;
    int c = (int)(idx % channels);
    int t = (int)((idx / channels) % seqLen);
    int maxJ = min(taps - 1, seqLen - 1 - t);
    float acc = 0.0f;
    for (int j = 0; j <= maxJ; j++) acc += w[j * channels + c] * dy[idx + (long)j * channels];
    dx[idx] = acc;
}

// One work item per (tap j, channel c), summing every row and step in ascending order.
__kernel void causal_dwconv1d_backward_kernel(
    __global const float* dy, __global const float* x, __global float* dw,
    int rows, int seqLen, int channels, int taps)
{
    int jc = get_global_id(0);
    if (jc >= taps * channels) return;
    int j = jc / channels, c = jc % channels;
    float acc = 0.0f;
    for (int r = 0; r < rows; r++) {
        long rowBase = (long)r * seqLen * channels;
        for (int t = j; t < seqLen; t++)
            acc += dy[rowBase + (long)t * channels + c] * x[rowBase + (long)(t - j) * channels + c];
    }
    dw[jc] = acc;
}

// Sparse routing & codebook primitives (ISparseRoutingBackend): zero atomics, deterministic ascending reductions.
__kernel void gather_row_values_forward(
    __global const float* values, __global const int* indices, __global float* output,
    int rows, int cols, int k)
{
    long gid = get_global_id(0);
    long total = (long)rows * k;
    if (gid >= total) return;
    int r = (int)(gid / k);
    int col = indices[gid];
    output[gid] = (col >= 0 && col < cols) ? values[(long)r * cols + col] : 0.0f;
}

__kernel void gather_row_values_backward(
    __global const float* gradOut, __global const int* indices, __global float* gradValues,
    int rows, int cols, int k)
{
    long gid = get_global_id(0);
    long total = (long)rows * cols;
    if (gid >= total) return;
    int r = (int)(gid / cols);
    int c = (int)(gid % cols);
    long kBase = (long)r * k;
    float acc = 0.0f;
    for (int j = 0; j < k; j++) {
        if (indices[kBase + j] == c) acc += gradOut[kBase + j];
    }
    gradValues[gid] = acc;
}

__kernel void topk_weighted_row_mix_forward(
    __global const float* table, __global const int* indices, __global const float* weights, __global float* output,
    int rows, int numEntries, int k, int channels)
{
    long gid = get_global_id(0);
    long total = (long)rows * channels;
    if (gid >= total) return;
    int r = (int)(gid / channels);
    int c = (int)(gid % channels);
    long kBase = (long)r * k;
    float acc = 0.0f;
    for (int j = 0; j < k; j++) {
        int entry = indices[kBase + j];
        if (entry >= 0 && entry < numEntries)
            acc += weights[kBase + j] * table[(long)entry * channels + c];
    }
    output[gid] = acc;
}

__kernel void topk_weighted_row_mix_backward_weights(
    __global const float* gradOut, __global const float* table, __global const int* indices, __global float* gradWeights,
    int rows, int numEntries, int k, int channels)
{
    long gid = get_global_id(0);
    long total = (long)rows * k;
    if (gid >= total) return;
    int r = (int)(gid / k);
    int entry = indices[gid];
    float acc = 0.0f;
    if (entry >= 0 && entry < numEntries) {
        long goBase = (long)r * channels;
        long tbBase = (long)entry * channels;
        for (int c = 0; c < channels; c++)
            acc += gradOut[goBase + c] * table[tbBase + c];
    }
    gradWeights[gid] = acc;
}

__kernel void sparse_zero_int32(__global int* buf, int offset, int count)
{
    long gid = get_global_id(0);
    if (gid < count) buf[(long)offset + gid] = 0;
}

__kernel void topk_csr_tile_counts(
    __global const int* indices, __global int* csr, int totalSlots, int numEntries, int numTiles, int offTile)
{
    int t = (int)get_global_id(0);
    if (t >= numTiles || totalSlots <= 0) return;
    int tileSpan = ((totalSlots - 1) / numTiles) + 1;
    if (t > totalSlots / tileSpan) return;
    int start = t * tileSpan;
    int rem = totalSlots - start;
    int end = start + (rem < tileSpan ? rem : tileSpan);
    long rowBase = (long)offTile + (long)t * numEntries;
    for (int s = start; s < end; s++) {
        int e = indices[s];
        if (e >= 0 && e < numEntries)
            csr[rowBase + e] += 1;
    }
}

__kernel void topk_csr_entry_prefix(
    __global int* csr, int numEntries, int numTiles, int offTile)
{
    int g = (int)get_global_id(0);
    if (g >= numEntries) return;
    int acc = 0;
    for (int t = 0; t < numTiles; t++) {
        long idx = (long)offTile + (long)t * numEntries + g;
        int c = csr[idx];
        csr[idx] = acc;
        acc += c;
    }
    csr[g] = acc;
}

__kernel void topk_csr_chunk_sums(
    __global int* csr, int numEntries, int offChunk)
{
    int cIdx = (int)get_global_id(0);
    if (cIdx >= 256) return;
    int acc = 0;
    if (numEntries > 0) {
        int chunkSpan = ((numEntries - 1) / 256) + 1;
        if (cIdx <= numEntries / chunkSpan) {
            int start = cIdx * chunkSpan;
            int rem = numEntries - start;
            int end = start + (rem < chunkSpan ? rem : chunkSpan);
            for (int g = start; g < end; g++) {
                int c = csr[g];
                csr[g] = acc;
                acc += c;
            }
        }
    }
    csr[offChunk + cIdx] = acc;
}

__kernel void topk_csr_chunk_finalize(
    __global int* csr, int numEntries, int offChunk)
{
    int g = (int)get_global_id(0);
    if (g > numEntries) return;
    if (g == numEntries) {
        int total = 0;
        for (int m = 0; m < 256; m++) total += csr[offChunk + m];
        csr[numEntries] = total;
        return;
    }
    int chunkSpan = ((numEntries - 1) / 256) + 1;
    int chunkIdx = g / chunkSpan;
    int baseOff = 0;
    for (int m = 0; m < chunkIdx; m++) baseOff += csr[offChunk + m];
    csr[g] += baseOff;
}

__kernel void topk_csr_scatter_slots(
    __global const int* indices, __global int* csr, int totalSlots, int numEntries, int numTiles, int offSorted, int offTile)
{
    int t = (int)get_global_id(0);
    if (t >= numTiles || totalSlots <= 0) return;
    int tileSpan = ((totalSlots - 1) / numTiles) + 1;
    if (t > totalSlots / tileSpan) return;
    int start = t * tileSpan;
    int rem = totalSlots - start;
    int end = start + (rem < tileSpan ? rem : tileSpan);
    long rowBase = (long)offTile + (long)t * numEntries;
    for (int s = start; s < end; s++) {
        int e = indices[s];
        if (e >= 0 && e < numEntries) {
            int localOff = csr[rowBase + e];
            csr[rowBase + e] = localOff + 1;
            int pos = csr[e] + localOff;
            csr[offSorted + pos] = s;
        }
    }
}

__kernel void topk_weighted_row_mix_backward_table(
    __global const float* gradOut, __global const float* weights, __global const int* csr, __global float* gradTable,
    int numEntries, int k, int channels, int offSorted)
{
    long gid = get_global_id(0);
    long total = (long)numEntries * channels;
    if (gid >= total) return;
    int g = (int)(gid / channels);
    int c = (int)(gid % channels);
    int start = csr[g];
    int end = csr[g + 1];
    float acc = 0.0f;
    for (int p = start; p < end; p++) {
        int slot = csr[offSorted + p];
        int r = slot / k;
        acc += weights[slot] * gradOut[(long)r * channels + c];
    }
    gradTable[gid] = acc;
}

__kernel void count_indices_accumulate_int32(
    __global const int* indices, volatile __global int* countsInt, int length, int numBins, int totalThreads)
{
    __local volatile int s_counts[256];
    int tid = (int)get_local_id(0);
    int bdim = (int)get_local_size(0);
    long gid = get_global_id(0);
    uint uLen = (uint)length;
    uint uStride = (uint)totalThreads;
    if (numBins <= 256) {
        for (int b = tid; b < numBins; b += bdim) s_counts[b] = 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (gid < totalThreads) {
            for (uint i = (uint)gid; i < uLen; i += uStride) {
                int bin = indices[i];
                if (bin >= 0 && bin < numBins) atomic_add(&s_counts[bin], 1);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int b = tid; b < numBins; b += bdim) {
            int c = s_counts[b];
            if (c != 0) atomic_add(&countsInt[b], c);
        }
    } else {
        if (gid < totalThreads) {
            for (uint i = (uint)gid; i < uLen; i += uStride) {
                int bin = indices[i];
                if (bin >= 0 && bin < numBins) atomic_add(&countsInt[bin], 1);
            }
        }
    }
}

__kernel void count_indices_finalize_float(__global int* countsBuf, int numBins)
{
    int gid = (int)get_global_id(0);
    if (gid < numBins) {
        int c = countsBuf[gid];
        countsBuf[gid] = as_int((float)c);
    }
}

__kernel void minmax_init_int32(__global int* outMinMax)
{
    int gid = (int)get_global_id(0);
    if (gid == 0) outMinMax[0] = 2147483647;
    else if (gid == 1) outMinMax[1] = (-2147483647 - 1);
}

__kernel void minmax_reduce_int32(
    __global const int* data, volatile __global int* outMinMax, int length, int totalThreads)
{
    __local volatile int s_min;
    __local volatile int s_max;
    int tid = (int)get_local_id(0);
    long gid = get_global_id(0);
    if (tid == 0) {
        s_min = 2147483647;
        s_max = (-2147483647 - 1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (gid < totalThreads) {
        uint uLen = (uint)length;
        uint uStride = (uint)totalThreads;
        int lo = 2147483647;
        int hi = (-2147483647 - 1);
        int any = 0;
        for (uint i = (uint)gid; i < uLen; i += uStride) {
            int v = data[i];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            any = 1;
        }
        if (any != 0) {
            atomic_min(&s_min, lo);
            atomic_max(&s_max, hi);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0 && s_min <= s_max) {
        atomic_min(&outMinMax[0], s_min);
        atomic_max(&outMinMax[1], s_max);
    }
}
";
    }

    public static string[] GetKernelNames()
    {
        return new[]
        {
            "gla_scan_forward",
            "gla_scan_backward_slices",
            "gla_scan_backward_reduce_slices",
            "causal_dwconv1d_forward",
            "causal_dwconv1d_backward_input",
            "causal_dwconv1d_backward_kernel",
            "gather_row_values_forward",
            "gather_row_values_backward",
            "topk_weighted_row_mix_forward",
            "topk_weighted_row_mix_backward_weights",
            "sparse_zero_int32",
            "topk_csr_tile_counts",
            "topk_csr_entry_prefix",
            "topk_csr_chunk_sums",
            "topk_csr_chunk_finalize",
            "topk_csr_scatter_slots",
            "topk_weighted_row_mix_backward_table",
            "count_indices_accumulate_int32",
            "count_indices_finalize_float",
            "minmax_init_int32",
            "minmax_reduce_int32"
        };
    }
}
