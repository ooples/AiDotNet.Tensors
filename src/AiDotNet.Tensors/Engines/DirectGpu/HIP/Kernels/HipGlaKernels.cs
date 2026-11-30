// Copyright (c) CrowdTrainer LLC. All rights reserved.
// HIP kernels for the fused Gated Linear Attention (GLA) sequence scan (issue ooples/AiDotNet#1464).
// Mirrors the CPU reference in CpuEngine.GlaScan.cs exactly:
//   per head, scalar-per-head gate g_t, matrix state S[di,ki]:
//     S_t[di,ki] = g_t * S_{t-1}[di,ki] + V_t[di] * K_t[ki]
//     O_t[di]    = sum_ki S_t[di,ki] * Q_t[ki]   (query contracts the key dim)
// One thread owns (batch b, head h, value-row di) and carries that row of the state
// (headDim floats) through the sequential time loop.

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

/// <summary>
/// HIP kernels for the fused GLA scan (forward + BPTT backward) on AMD GPUs.
/// </summary>
internal static class HipGlaKernels
{
    // Max headDim supported by the register-resident state row. Matches the CPU
    // path's expectation that headDim = modelDim / numHeads is modest.
    public const int MaxHeadDim = 256;

    /// <summary>gla_scan_backward_slices, the HIP implementation (256-thread blocks, shared-memory reductions and a
    /// Scratch workspace; not the CUDA slice kernel, which uses 512 or 1,024 threads and warp shuffles): threads per
    /// block and the most key columns one block (slice) owns. Plain shared-memory reductions, so the 64-lane CDNA
    /// wavefront needs nothing else.</summary>
    internal const int SliceThreads = 256;
    internal const int SliceColumns = 32;

    /// <summary>The column-slice count gla_scan_backward_slices splits a head's state into.</summary>
    internal static int SliceCount(int headDim) => (headDim + SliceColumns - 1) / SliceColumns;

    /// <summary>gla_scan_backward_slices' dynamic shared memory: dQ/dK/dG partials per thread, the dG column sums and the
    /// [headDim][SliceColumns + 1] dV tile.</summary>
    internal static int SliceSharedBytes(int headDim) => (3 * SliceThreads + SliceColumns + headDim * (SliceColumns + 1)) * sizeof(float);


    public static string GetSource()
    {
        return @"
#include <hip/hip_runtime.h>

#define GLA_MAX_HEADDIM 256
#define GLA_SL_THREADS 256
#define GLA_SL_CW 32

// Forward: output[b,t,h,di] = sum_ki S_t[di,ki] * Q[b,t,h,ki].
// Thread = (b, h, di). Carries state row S[di,ki] (ki in [0,headDim)) across time.
extern ""C"" __global__ __launch_bounds__(1024) void gla_scan_forward(
    const float* Q, const float* K, const float* V, const float* G,
    float* output,
    int batch, int seqLen, int modelDim, int numHeads, int headDim)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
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

// Checkpointed BPTT backward over column slices. Each (batch, head) state is split by key column into nSlices slices of
// at most GLA_SL_CW columns; one GLA_SL_THREADS block per (batch, head, slice): lane c = tid % GLA_SL_CW owns column
// slice*sw + c and row group w = tid / GLA_SL_CW owns rows di = w + j*SLW, all in registers. The recurrence is
// elementwise in the state, so a slice's forward pass, checkpoints (Ckpt, the state entering each chunk) and chunk
// recompute (Scratch) need nothing from other slices. Per position the reductions run in a fixed order through shared
// memory: dQ/dK sum a column over the row groups, dV sums a row over the slice's columns, dG sums everything. dQ/dK are
// complete within a slice and are stored directly; dV and dG get one partial per slice (dVpart/dGpart, slice-major),
// which gla_scan_backward_reduce_slices adds in slice order; with one slice the partials are dV and dG themselves.
// No atomics: the result is deterministic and every output element is stored, so nothing needs zero-filling.
// Checkpoint and scratch states are element-contiguous (e = di*headDim + ki), so a row group's accesses are coalesced.
// (This replaces a kernel whose threads each walked a whole state row and atomically added into the same dQ[ki] and
// dK[ki] in lockstep: 14.5 ms per call at batch 16, seqLen 256, 4 heads of 65 vs 0.9 ms for the forward.)
template <int SLW, int SLE>
__device__ __forceinline__ void gla_bwd_slices(
    const float* __restrict__ dOut, const float* __restrict__ Q, const float* __restrict__ K,
    const float* __restrict__ V, const float* __restrict__ G,
    float* __restrict__ Ckpt, float* __restrict__ Scratch,
    float* __restrict__ dQ, float* __restrict__ dK, float* __restrict__ dVpart, float* __restrict__ dGpart,
    int batch, int seqLen, int modelDim, int numHeads, int headDim, int chunk, int nSlices)
{
    extern __shared__ float slSmem[];
    float* red = slSmem;                         // [3][threads] per-thread dQ, dK, dG partials
    float* gsum = red + 3 * SLW * GLA_SL_CW;     // [GLA_SL_CW]
    float* tile = gsum + GLA_SL_CW;              // [headDim][GLA_SL_CW + 1] dV terms, odd stride

    long bh = blockIdx.x / nSlices;
    int slice = (int)(blockIdx.x % nSlices);
    if (bh >= (long)batch * numHeads) return;
    int b = (int)(bh / numHeads), h = (int)(bh % numHeads);
    int tid = threadIdx.x;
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

    float S[SLE], dS[SLE];
#pragma unroll
    for (int j = 0; j < SLE; j++) { S[j] = 0.0f; dS[j] = 0.0f; }

    // Pass 1: forward scan of this slice, saving S_{t0-1} at every chunk start.
    if (own) {
        for (int t = 0; t < seqLen; t++) {
            int baseOff = (b * seqLen + t) * modelDim + hOff;
            float g = G[(b * seqLen + t) * numHeads + h];
            float kk = K[baseOff + ki];
            bool save = (t % chunk) == 0;
            long ck = (bh * nChunks + t / chunk) * hh + ki;
#pragma unroll
            for (int j = 0; j < SLE; j++) {
                int di = w + j * SLW;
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
#pragma unroll
            for (int j = 0; j < SLE; j++) {
                int di = w + j * SLW;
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
#pragma unroll
                for (int j = 0; j < SLE; j++) {
                    int di = w + j * SLW;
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
                const float* prev = (t > t0) ? Scratch + (bh * chunk + (t - 1 - t0)) * hh + ki : Ckpt + ck;
#pragma unroll
                for (int j = 0; j < SLE; j++) {
                    int di = w + j * SLW;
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
            red[(SLW * GLA_SL_CW) + tid] = dk;
            red[2 * (SLW * GLA_SL_CW) + tid] = pg;
            __syncthreads();
            if (tid < GLA_SL_CW) {
                float aq = 0.0f, ak = 0.0f, ag = 0.0f;
                for (int r = 0; r < SLW; r++) {
                    aq += red[r * GLA_SL_CW + tid];
                    ak += red[(SLW * GLA_SL_CW) + r * GLA_SL_CW + tid];
                    ag += red[2 * (SLW * GLA_SL_CW) + r * GLA_SL_CW + tid];
                }
                if (tid < cols) { dQ[baseOff + k0 + tid] = aq; dK[baseOff + k0 + tid] = ak; }
                gsum[tid] = ag;
            }
            for (int r = tid; r < headDim; r += SLW * GLA_SL_CW) {
                float acc = 0.0f;
                for (int cc = 0; cc < cols; cc++) acc += tile[r * (GLA_SL_CW + 1) + cc];
                dVpart[slice * nV + baseOff + r] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                float acc = 0.0f;
                for (int cc = 0; cc < GLA_SL_CW; cc++) acc += gsum[cc];
                dGpart[slice * nG + gOff] = acc;
            }
        }
    }
}

extern ""C"" __global__ __launch_bounds__(GLA_SL_THREADS) void gla_scan_backward_slices_e16(
    const float* dOut, const float* Q, const float* K, const float* V, const float* G, float* Ckpt, float* Scratch,
    float* dQ, float* dK, float* dVpart, float* dGpart,
    int batch, int seqLen, int modelDim, int numHeads, int headDim, int chunk, int nSlices)
{ gla_bwd_slices<GLA_SL_THREADS / GLA_SL_CW, 16>(dOut, Q, K, V, G, Ckpt, Scratch, dQ, dK, dVpart, dGpart,
    batch, seqLen, modelDim, numHeads, headDim, chunk, nSlices); }

extern ""C"" __global__ __launch_bounds__(GLA_SL_THREADS) void gla_scan_backward_slices_e32(
    const float* dOut, const float* Q, const float* K, const float* V, const float* G, float* Ckpt, float* Scratch,
    float* dQ, float* dK, float* dVpart, float* dGpart,
    int batch, int seqLen, int modelDim, int numHeads, int headDim, int chunk, int nSlices)
{ gla_bwd_slices<GLA_SL_THREADS / GLA_SL_CW, 32>(dOut, Q, K, V, G, Ckpt, Scratch, dQ, dK, dVpart, dGpart,
    batch, seqLen, modelDim, numHeads, headDim, chunk, nSlices); }

// Adds the per-slice dV / dG partials of gla_scan_backward_slices in slice order (deterministic).
extern ""C"" __global__ void gla_scan_backward_reduce_slices(
    const float* __restrict__ dVpart, const float* __restrict__ dGpart, float* __restrict__ dV, float* __restrict__ dG,
    int nV, int nG, int nSlices)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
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
extern ""C"" __global__ void causal_dwconv1d_forward(
    const float* x, const float* w, float* y, int rows, int seqLen, int channels, int taps)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * seqLen * channels;
    if (idx >= total) return;
    int c = (int)(idx % channels);
    int t = (int)((idx / channels) % seqLen);
    int maxJ = min(taps - 1, t);
    float acc = 0.0f;
    for (int j = 0; j <= maxJ; j++) acc += w[j * channels + c] * x[idx - (long)j * channels];
    y[idx] = acc;
}

extern ""C"" __global__ void causal_dwconv1d_backward_input(
    const float* dy, const float* w, float* dx, int rows, int seqLen, int channels, int taps)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * seqLen * channels;
    if (idx >= total) return;
    int c = (int)(idx % channels);
    int t = (int)((idx / channels) % seqLen);
    int maxJ = min(taps - 1, seqLen - 1 - t);
    float acc = 0.0f;
    for (int j = 0; j <= maxJ; j++) acc += w[j * channels + c] * dy[idx + (long)j * channels];
    dx[idx] = acc;
}

// Block (32 channel lanes x 8 groups) per (32-channel tile, tap): group g sums steps g, g + 8, ... of the flattened
// [rows * seqLen] grid (lanes read consecutive channels, so loads coalesce), then lane 0..31 of group 0 adds the 8
// partials in a fixed order. Launch: grid (ceil(C / 32), K), block (32, 8).
extern ""C"" __global__ void causal_dwconv1d_backward_kernel(
    const float* dy, const float* x, float* dw, int rows, int seqLen, int channels, int taps)
{
    __shared__ float partial[8][32];
    int lane = threadIdx.x, group = threadIdx.y;
    int c = blockIdx.x * 32 + lane;
    int j = blockIdx.y;
    float acc = 0.0f;
    if (c < channels) {
        long steps = (long)rows * seqLen;
        for (long rt = group; rt < steps; rt += 8) {
            int t = (int)(rt % seqLen);
            if (t >= j) acc += dy[rt * channels + c] * x[(rt - j) * channels + c];
        }
    }
    partial[group][lane] = acc;
    __syncthreads();
    if (group == 0 && c < channels) {
        float s = 0.0f;
        for (int g = 0; g < 8; g++) s += partial[g][lane];
        dw[j * channels + c] = s;
    }
}

// Sparse routing & codebook primitives (ISparseRoutingBackend): zero atomics, deterministic ascending reductions.
extern ""C"" __global__ void gather_row_values_forward(
    const float* values, const int* indices, float* output, int rows, int cols, int k)
{
    long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * k;
    if (gid >= total) return;
    int r = (int)(gid / k);
    int col = indices[gid];
    output[gid] = (col >= 0 && col < cols) ? values[(long)r * cols + col] : 0.0f;
}

extern ""C"" __global__ void gather_row_values_backward(
    const float* gradOut, const int* indices, float* gradValues, int rows, int cols, int k)
{
    long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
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

extern ""C"" __global__ void topk_weighted_row_mix_forward(
    const float* table, const int* indices, const float* weights, float* output,
    int rows, int numEntries, int k, int channels)
{
    long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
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

extern ""C"" __global__ void topk_weighted_row_mix_backward_weights(
    const float* gradOut, const float* table, const int* indices, float* gradWeights,
    int rows, int numEntries, int k, int channels)
{
    long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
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

extern ""C"" __global__ void sparse_zero_int32(int* buf, int offset, int count)
{
    long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < count) buf[(long)offset + gid] = 0;
}

extern ""C"" __global__ void topk_csr_tile_counts(
    const int* indices, int* csr, int totalSlots, int numEntries, int numTiles, int offTile)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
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

extern ""C"" __global__ void topk_csr_entry_prefix(
    int* csr, int numEntries, int numTiles, int offTile)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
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

extern ""C"" __global__ void topk_csr_chunk_sums(
    int* csr, int numEntries, int offChunk)
{
    int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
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

extern ""C"" __global__ void topk_csr_chunk_finalize(
    int* csr, int numEntries, int offChunk)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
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

extern ""C"" __global__ void topk_csr_scatter_slots(
    const int* indices, int* csr, int totalSlots, int numEntries, int numTiles, int offSorted, int offTile)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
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

extern ""C"" __global__ void topk_weighted_row_mix_backward_table(
    const float* gradOut, const float* weights, const int* csr, float* gradTable,
    int numEntries, int k, int channels, int offSorted)
{
    long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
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

extern ""C"" __global__ void count_indices_accumulate_int32(
    const int* indices, int* countsInt, int length, int numBins, int totalThreads)
{
    __shared__ int s_counts[256];
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    long gid = (long)blockIdx.x * bdim + tid;
    unsigned int uLen = (unsigned int)length;
    unsigned int uStride = (unsigned int)totalThreads;
    if (numBins <= 256) {
        for (int b = tid; b < numBins; b += bdim) s_counts[b] = 0;
        __syncthreads();
        if (gid < totalThreads) {
            for (unsigned int i = (unsigned int)gid; i < uLen; i += uStride) {
                int bin = indices[i];
                if (bin >= 0 && bin < numBins) atomicAdd(&s_counts[bin], 1);
            }
        }
        __syncthreads();
        for (int b = tid; b < numBins; b += bdim) {
            int c = s_counts[b];
            if (c != 0) atomicAdd(&countsInt[b], c);
        }
    } else {
        if (gid < totalThreads) {
            for (unsigned int i = (unsigned int)gid; i < uLen; i += uStride) {
                int bin = indices[i];
                if (bin >= 0 && bin < numBins) atomicAdd(&countsInt[bin], 1);
            }
        }
    }
}

extern ""C"" __global__ void count_indices_finalize_float(int* countsBuf, int numBins)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < numBins) {
        int c = countsBuf[gid];
        ((float*)countsBuf)[gid] = (float)c;
    }
}

extern ""C"" __global__ void minmax_init_int32(int* outMinMax)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid == 0) outMinMax[0] = 2147483647;
    else if (gid == 1) outMinMax[1] = (-2147483647 - 1);
}

extern ""C"" __global__ void minmax_reduce_int32(
    const int* data, int* outMinMax, int length, int totalThreads)
{
    __shared__ int s_min;
    __shared__ int s_max;
    int tid = threadIdx.x;
    long gid = (long)blockIdx.x * blockDim.x + tid;
    if (tid == 0) {
        s_min = 2147483647;
        s_max = (-2147483647 - 1);
    }
    __syncthreads();
    if (gid < totalThreads) {
        unsigned int uLen = (unsigned int)length;
        unsigned int uStride = (unsigned int)totalThreads;
        int lo = 2147483647;
        int hi = (-2147483647 - 1);
        int any = 0;
        for (unsigned int i = (unsigned int)gid; i < uLen; i += uStride) {
            int v = data[i];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            any = 1;
        }
        if (any != 0) {
            atomicMin(&s_min, lo);
            atomicMax(&s_max, hi);
        }
    }
    __syncthreads();
    if (tid == 0 && s_min <= s_max) {
        atomicMin(&outMinMax[0], s_min);
        atomicMax(&outMinMax[1], s_max);
    }
}
";
    }

    public static string[] GetKernelNames()
    {
        return new[]
        {
            "gla_scan_forward",
            "gla_scan_backward_slices_e16",
            "gla_scan_backward_slices_e32",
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
