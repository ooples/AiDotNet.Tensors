// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

/// <summary>
/// The jagged-rows grouped GEMM (torch grouped_mm, 2-D a x 3-D b) as single-launch CUDA kernels: the group offsets are
/// read on the device, so a whole grouped GEMM is one launch whatever the number of groups, and no host loop or
/// per-group vendor-BLAS call is involved.
/// </summary>
/// <remarks>
/// <para><c>grouped_gemm_rows_f32</c>: <c>y[r, :] = a[r, :] · op(b[g(r)]) (+ bias)</c>, where row r belongs to group g
/// when <c>ends[g-1] &lt;= r &lt; ends[g]</c>. Row tiles are counted per group, so no tile straddles two groups and
/// nothing is padded to the largest group. The grid has <c>ceil(M / 64) + G</c> row-tile slots, which is at least the
/// number of per-group tiles plus the tiles that zero the rows past the last offset (rows past <c>ends[G-1]</c> are
/// zero, as torch defines them). Each block finds its tile from the offsets alone.</para>
/// <para><c>grouped_gemm_wgrad_f32</c>: <c>w[g] = a_g^T · c_g</c> ([G, K, N]), the rows of group g reduced in chunks
/// of 16; an empty group's block writes zeros.</para>
/// <para>Offsets are read as ints, or (<c>endsFloat</c>) as floats holding integers, and are clamped on the device to a
/// non-decreasing range within [0, M], so malformed offsets never read or write out of bounds.</para>
/// <para>Fusion hooks (the compiled-plan gather / activation fusion): <c>gidx</c>, when not null, gathers the rows of a
/// (output row r reads a[gidx[r]], a float index clamped to a's <c>aRows</c> rows) in both kernels, so a gather
/// feeding the GEMM is never materialized; <c>act</c> = 1 applies ReLU to the forward's output.</para>
/// <para>Both use 64 x 64 output tiles, 256 threads, 4 x 4 accumulators per thread and IEEE fp32 FMAs (no TF32), with
/// the operands staged through shared memory.</para>
/// </remarks>
internal static class CudaGroupedGemmKernels
{
    internal const string ForwardName = "grouped_gemm_rows_f32";
    internal const string WeightGradName = "grouped_gemm_wgrad_f32";

    /// <summary>Output tile edge (rows and columns) of both kernels.</summary>
    internal const int Tile = 64;

    /// <summary>Threads per block.</summary>
    internal const int Threads = 256;

    public static string[] GetKernelNames() => new[] { ForwardName, WeightGradName };

    public static string GetSource() => @"
#define GG_T 64
#define GG_KC 16

// Offset g, read as an int or (endsFloat) as a float holding an integer, clamped to a non-decreasing [prev, M] so
// malformed offsets can never index out of bounds.
__device__ __forceinline__ int gg_end(const int* __restrict__ ends, int endsFloat, int g, int prev, int M)
{
    int e = endsFloat ? (int)__int_as_float(ends[g]) : ends[g];
    return e < prev ? prev : (e > M ? M : e);
}

// The row of a that output row r reads: r itself, or (gather prologue) the float index gidx[r], clamped to a's rows.
__device__ __forceinline__ long gg_src(const float* __restrict__ gidx, int r, int aRows)
{
    if (gidx == 0) return r;
    int s = __float2int_rn(gidx[r]);
    return s < 0 ? 0 : (s >= aRows ? aRows - 1 : s);
}

// The tile owned by slot t: its group (or -1 for a tail tile that zeroes rows past the last offset) and first row.
__device__ __forceinline__ void gg_find_tile(const int* __restrict__ ends, int endsFloat, int G, int M, int t, int* group, int* row0)
{
    int start = 0, seen = 0;
    for (int g = 0; g < G; g++)
    {
        int e = gg_end(ends, endsFloat, g, start, M);
        int nt = (e - start + GG_T - 1) / GG_T;
        if (t < seen + nt) { *group = g; *row0 = start + (t - seen) * GG_T; return; }
        seen += nt;
        start = e;
    }
    // Past the group tiles: tail tiles over [last, M).
    *group = -1;
    *row0 = start + (t - seen) * GG_T;
}

extern ""C"" __global__ __launch_bounds__(256)
void grouped_gemm_rows_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y,
    const int* __restrict__ ends, const float* __restrict__ bias, int M, int N, int K, int G, int transB, int biasMode,
    int endsFloat, const float* __restrict__ gidx, int aRows, int act)
{
    __shared__ float sa[GG_KC][GG_T + 4];
    __shared__ float sb[GG_KC][GG_T + 4];
    __shared__ int s_group, s_row0, s_end;
    const int tid = threadIdx.x;
    if (tid == 0)
    {
        int g, r0;
        gg_find_tile(ends, endsFloat, G, M, blockIdx.x, &g, &r0);
        s_group = g;
        s_row0 = r0;
        // The group's clamped end, recomputed in order so it matches gg_find_tile's view of the offsets.
        int e = 0, prev = 0;
        if (g >= 0)
            for (int i = 0; i <= g; i++) { e = gg_end(ends, endsFloat, i, prev, M); prev = e; }
        s_end = e;
    }
    __syncthreads();
    const int g = s_group, row0 = s_row0;
    const int col0 = blockIdx.y * GG_T;
    const int tr = tid / 16, tc = tid % 16;
    if (row0 >= M) return;
    if (g < 0)
    {
        // Tail tile: rows past the last offset are zero.
        for (int i = 0; i < 4; i++)
        {
            int row = row0 + tr * 4 + i;
            if (row >= M) continue;
            for (int j = 0; j < 4; j++)
            {
                int col = col0 + tc * 4 + j;
                if (col < N) y[(long)row * N + col] = 0.0f;
            }
        }
        return;
    }
    const int gEnd = s_end;
    const float* bg = b + (long)g * K * N;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += GG_KC)
    {
        // a tile [64 rows][16 k], stored transposed as sa[k][row]; 1024 values over 256 threads.
#pragma unroll
        for (int q = 0; q < 4; q++)
        {
            int idx = tid + q * 256;
            int r = idx / GG_KC, kk = idx % GG_KC;
            int row = row0 + r, kcol = k0 + kk;
            sa[kk][r] = (row < gEnd && kcol < K) ? a[gg_src(gidx, row, aRows) * K + kcol] : 0.0f;
            float bv = 0.0f;
            if (transB)
            {
                // b[g] is [N, K]: consecutive threads walk k.
                int n = col0 + idx / GG_KC, kb = k0 + idx % GG_KC;
                if (n < N && kb < K) bv = bg[(long)n * K + kb];
                sb[idx % GG_KC][idx / GG_KC] = bv;
            }
            else
            {
                // b[g] is [K, N]: consecutive threads walk n.
                int kb = k0 + idx / GG_T, n = col0 + idx % GG_T;
                if (n < N && kb < K) bv = bg[(long)kb * N + n];
                sb[idx / GG_T][idx % GG_T] = bv;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GG_KC; kk++)
        {
            float av[4], bw[4];
#pragma unroll
            for (int i = 0; i < 4; i++) av[i] = sa[kk][tr * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; j++) bw[j] = sb[kk][tc * 4 + j];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = __fmaf_rn(av[i], bw[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        int row = row0 + tr * 4 + i;
        if (row >= gEnd) continue;
#pragma unroll
        for (int j = 0; j < 4; j++)
        {
            int col = col0 + tc * 4 + j;
            if (col >= N) continue;
            float v = acc[i][j];
            if (biasMode == 1) v += bias[col];
            else if (biasMode == 2) v += bias[(long)g * N + col];
            if (act == 1) v = v > 0.0f ? v : 0.0f;
            y[(long)row * N + col] = v;
        }
    }
}

extern ""C"" __global__ __launch_bounds__(256)
void grouped_gemm_wgrad_f32(const float* __restrict__ a, const float* __restrict__ c, float* __restrict__ w,
    const int* __restrict__ ends, int M, int K, int N, int G, int endsFloat, const float* __restrict__ gidx, int aRows)
{
    __shared__ float sa[GG_KC][GG_T + 4];
    __shared__ float sc[GG_KC][GG_T + 4];
    const int g = blockIdx.x;
    const int k0 = blockIdx.y * GG_T, n0 = blockIdx.z * GG_T;
    const int tid = threadIdx.x;
    const int tr = tid / 16, tc = tid % 16;
    int gs = 0, ge = 0;
    for (int i = 0; i <= g; i++) { gs = ge; ge = gg_end(ends, endsFloat, i, ge, M); }
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int r0 = gs; r0 < ge; r0 += GG_KC)
    {
#pragma unroll
        for (int q = 0; q < 4; q++)
        {
            int idx = tid + q * 256;
            int rr = idx / GG_T, cc = idx % GG_T;
            int row = r0 + rr;
            sa[rr][cc] = (row < ge && k0 + cc < K) ? a[gg_src(gidx, row, aRows) * K + k0 + cc] : 0.0f;
            sc[rr][cc] = (row < ge && n0 + cc < N) ? c[(long)row * N + n0 + cc] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int rr = 0; rr < GG_KC; rr++)
        {
            float av[4], cv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) av[i] = sa[rr][tr * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; j++) cv[j] = sc[rr][tc * 4 + j];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = __fmaf_rn(av[i], cv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        int k = k0 + tr * 4 + i;
        if (k >= K) continue;
#pragma unroll
        for (int j = 0; j < 4; j++)
        {
            int n = n0 + tc * 4 + j;
            if (n < N) w[((long)g * K + k) * N + n] = acc[i][j];
        }
    }
}
";
}
