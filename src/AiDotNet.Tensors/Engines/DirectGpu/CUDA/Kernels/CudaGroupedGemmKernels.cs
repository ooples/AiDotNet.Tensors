// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Collections.Generic;
using System.Text;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

/// <summary>
/// The jagged-rows grouped GEMM (torch grouped_mm, 2-D a x 3-D b) as single-launch CUDA kernels: the group offsets are
/// read on the device, so a whole grouped GEMM is one launch whatever the number of groups, and no host loop or
/// per-group vendor-BLAS call is involved.
/// </summary>
/// <remarks>
/// <para><c>grouped_gemm_rows_f32_*</c>: <c>y[r, :] = a[r, :] · op(b[g(r)]) (+ bias)</c>, where row r belongs to group
/// g when <c>ends[g-1] &lt;= r &lt; ends[g]</c>. Row tiles are counted per group, so no tile straddles two groups and
/// nothing is padded to the largest group. The grid has <c>ceil(M / BM) + G</c> row-tile slots, which is at least the
/// number of per-group tiles plus the tiles that zero the rows past the last offset (rows past <c>ends[G-1]</c> are
/// zero, as torch defines them). Each block finds its tile from the offsets alone.</para>
/// <para><c>grouped_gemm_wgrad_f32_*</c>: <c>w[g] = a_g^T · c_g</c> ([G, K, N]), the rows of group g reduced in chunks
/// of KC; an empty group's block writes zeros.</para>
/// <para>Each kernel is a family of tile shapes (<see cref="ForwardTiles"/>, <see cref="WeightGradTiles"/>; 256
/// threads, TM x TN accumulators per thread) that the backend autotunes per (N, K, transB). Every shape accumulates each
/// output in the same order (k ascending, or rows ascending), so the choice never changes a result bit. The operand
/// tiles are double-buffered through shared memory: the next KC-deep slice is read from global memory into registers
/// while the current one is multiplied, with one barrier per slice. IEEE fp32 FMAs (no TF32).</para>
/// <para>Offsets are read as ints, or (<c>endsFloat</c>) as floats holding integers, and are clamped on the device to a
/// non-decreasing range within [0, M], so malformed offsets never read or write out of bounds.</para>
/// <para>Fusion hooks (the compiled-plan gather / activation fusion): <c>gidx</c>, when not null, gathers the rows of a
/// (output row r reads a[gidx[r]], a float index clamped to a's <c>aRows</c> rows) in both kernels, so a gather
/// feeding the GEMM is never materialized; <c>act</c> = 1 applies ReLU to the forward's output.</para>
/// </remarks>
internal static class CudaGroupedGemmKernels
{
    /// <summary>Threads per block of every shape.</summary>
    internal const int Threads = 256;

    /// <summary>
    /// A tile shape: BM x BN outputs per block, TM x TN per thread ((BM / TM) * (BN / TN) = 256), and KC, the depth of
    /// each double-buffered slice (k columns for the forward, rows for the weight gradient).
    /// </summary>
    internal readonly struct TileShape
    {
        internal TileShape(int bm, int bn, int tm, int tn, int kc = 16) { BM = bm; BN = bn; TM = tm; TN = tn; KC = kc; }
        internal int KC { get; }
        internal int BM { get; }
        internal int BN { get; }
        internal int TM { get; }
        internal int TN { get; }
    }

    /// <summary>Forward shapes (rows x columns of y); index 0 is the default used before a shape is tuned.</summary>
    internal static readonly TileShape[] ForwardTiles =
    {
        new(64, 64, 4, 4), new(128, 64, 8, 4), new(64, 128, 4, 8), new(128, 128, 8, 8),
        new(64, 32, 4, 2), new(32, 64, 2, 4), new(128, 32, 8, 2), new(32, 32, 2, 2),
        new(64, 64, 4, 4, 32), new(64, 32, 4, 2, 32), new(32, 64, 2, 4, 32),
    };

    /// <summary>Weight-gradient shapes (K x N of w[g]); index 0 is the default.</summary>
    internal static readonly TileShape[] WeightGradTiles =
    {
        new(64, 64, 4, 4), new(128, 64, 8, 4), new(64, 128, 4, 8), new(128, 128, 8, 8),
        new(64, 32, 4, 2), new(32, 64, 2, 4), new(32, 32, 2, 2),
        new(64, 64, 4, 4, 32), new(64, 32, 4, 2, 32), new(32, 64, 2, 4, 32), new(32, 32, 2, 2, 32),
    };

    internal static string ForwardName(TileShape s) => $"grouped_gemm_rows_f32_{s.BM}x{s.BN}x{s.KC}";

    internal static string WeightGradName(TileShape s) => $"grouped_gemm_wgrad_f32_{s.BM}x{s.BN}x{s.KC}";

    public static string[] GetKernelNames()
    {
        var names = new List<string>();
        foreach (var s in ForwardTiles) names.Add(ForwardName(s));
        foreach (var s in WeightGradTiles) names.Add(WeightGradName(s));
        return names.ToArray();
    }

    public static string GetSource()
    {
        var sb = new StringBuilder(Body);
        foreach (var s in ForwardTiles)
            sb.Append($@"
extern ""C"" __global__ __launch_bounds__(256)
void {ForwardName(s)}(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y,
    const int* __restrict__ ends, const float* __restrict__ bias, int M, int N, int K, int G, int transB, int biasMode,
    int endsFloat, const float* __restrict__ gidx, int aRows, int act)
{{ gg_rows<{s.BM}, {s.BN}, {s.TM}, {s.TN}, {s.KC}>(a, b, y, ends, bias, M, N, K, G, transB, biasMode, endsFloat, gidx, aRows, act); }}
");
        foreach (var s in WeightGradTiles)
            sb.Append($@"
extern ""C"" __global__ __launch_bounds__(256)
void {WeightGradName(s)}(const float* __restrict__ a, const float* __restrict__ c, float* __restrict__ w,
    const int* __restrict__ ends, int M, int K, int N, int G, int endsFloat, const float* __restrict__ gidx, int aRows)
{{ gg_wgrad<{s.BM}, {s.BN}, {s.TM}, {s.TN}, {s.KC}>(a, c, w, ends, M, K, N, G, endsFloat, gidx, aRows); }}
");
        return sb.ToString();
    }

    /// <summary>
    /// The shared device code: offsets, tile lookup, and the two GEMM cores templated on a tile shape and an operand
    /// policy P (how A, B or C elements are read and how an output is stored). The plain grouped GEMM above is
    /// <c>gg_rows</c> / <c>gg_wgrad</c> over the plain policies; <see cref="CudaMoeGemmKernels"/> instantiates the cores
    /// over the fused MoE layer's policies.
    /// </summary>
    internal const string Body = @"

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

// The tile owned by slot t (BM rows each): its group (or -1 for a tail tile that zeroes rows past the last offset),
// its first row, and the group's clamped end.
template <int BM>
__device__ __forceinline__ void gg_find_tile(const int* __restrict__ ends, int endsFloat, int G, int M, int t,
    int* group, int* row0, int* end)
{
    int start = 0, seen = 0;
    for (int g = 0; g < G; g++)
    {
        int e = gg_end(ends, endsFloat, g, start, M);
        int nt = (e - start + BM - 1) / BM;
        if (t < seen + nt) { *group = g; *row0 = start + (t - seen) * BM; *end = e; return; }
        seen += nt;
        start = e;
    }
    *group = -1;
    *row0 = start + (t - seen) * BM;
    *end = M;
}

// y[r, n] = sum_k A(r, k) B(g(r), k, n), stored through the policy. P supplies: Row row(r) (per-row state read once
// per tile), float a(Row, k), float b(g, k, n), int transB (whether b is read k-fastest), store(g, r, n, v), zero(r, n).
template <int BM, int BN, int TM, int TN, int GG_KC, class P>
__device__ __forceinline__ void gg_rows_core(const P& p, const int* __restrict__ ends, int endsFloat, int M, int N,
    int K, int G)
{
    constexpr int TX = BN / TN;
    constexpr int LA = BM * GG_KC / 256;
    constexpr int LB = GG_KC * BN / 256;
    __shared__ __align__(16) float sa[2][GG_KC][BM + 4];
    __shared__ __align__(16) float sb[2][GG_KC][BN + 4];
    __shared__ int s_group, s_row0, s_end;
    const int tid = threadIdx.x;
    if (tid == 0)
    {
        int g, r0, e;
        gg_find_tile<BM>(ends, endsFloat, G, M, blockIdx.x, &g, &r0, &e);
        s_group = g; s_row0 = r0; s_end = e;
    }
    __syncthreads();
    const int g = s_group, row0 = s_row0, gEnd = s_end;
    const int col0 = blockIdx.y * BN;
    if (row0 >= M) return;
    if (g < 0)
    {
        // Tail tile: rows past the last offset are zero.
        for (int e = tid; e < BM * BN; e += 256)
        {
            int row = row0 + e / BN, col = col0 + e % BN;
            if (row < M && col < N) p.zero(row, col);
        }
        return;
    }
    const int tr = tid / TX, tc = tid % TX;
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0.0f;
    float ra[LA], rb[LB];
    typename P::Row src[LA];
    bool live[LA];
#pragma unroll
    for (int q = 0; q < LA; q++)
    {
        int row = row0 + (tid + q * 256) / GG_KC;
        live[q] = row < gEnd;
        src[q] = live[q] ? p.row(row) : typename P::Row();
    }
    const int nk = (K + GG_KC - 1) / GG_KC;
    for (int c = -1; c < nk; c++)
    {
        // Read slice c + 1 into registers while slice c (in shared buffer c & 1) is multiplied.
        if (c + 1 < nk)
        {
            const int k0 = (c + 1) * GG_KC;
#pragma unroll
            for (int q = 0; q < LA; q++)
            {
                int kcol = k0 + (tid + q * 256) % GG_KC;
                ra[q] = (live[q] && kcol < K) ? p.a(src[q], kcol) : 0.0f;
            }
#pragma unroll
            for (int q = 0; q < LB; q++)
            {
                int idx = tid + q * 256;
                float bv = 0.0f;
                if (p.transB)
                {
                    int n = col0 + idx / GG_KC, kb = k0 + idx % GG_KC;
                    if (n < N && kb < K) bv = p.b(g, kb, n);
                }
                else
                {
                    int kb = k0 + idx / BN, n = col0 + idx % BN;
                    if (n < N && kb < K) bv = p.b(g, kb, n);
                }
                rb[q] = bv;
            }
        }
        if (c >= 0)
        {
            const int cur = c & 1;
            // The last slice stops at K: a padded (zero) term would turn a -0 sum into +0, so the result would depend
            // on the slice width (every tile shape must produce the same bits).
            const int kEnd = min(GG_KC, K - c * GG_KC);
#pragma unroll
            for (int kk = 0; kk < GG_KC; kk++)
            {
                if (kk >= kEnd) break;
                float av[TM], bw[TN];
#pragma unroll
                for (int i = 0; i < TM; i++) av[i] = sa[cur][kk][tr * TM + i];
#pragma unroll
                for (int j = 0; j < TN; j++) bw[j] = sb[cur][kk][tc * TN + j];
#pragma unroll
                for (int i = 0; i < TM; i++)
#pragma unroll
                    for (int j = 0; j < TN; j++) acc[i][j] = __fmaf_rn(av[i], bw[j], acc[i][j]);
            }
        }
        if (c + 1 < nk)
        {
            // Buffer (c + 1) & 1 was last read in iteration c - 1, which ended with the barrier below.
            const int nxt = (c + 1) & 1;
#pragma unroll
            for (int q = 0; q < LA; q++)
            {
                int idx = tid + q * 256;
                sa[nxt][idx % GG_KC][idx / GG_KC] = ra[q];
            }
#pragma unroll
            for (int q = 0; q < LB; q++)
            {
                int idx = tid + q * 256;
                if (p.transB) sb[nxt][idx % GG_KC][idx / GG_KC] = rb[q];
                else sb[nxt][idx / BN][idx % BN] = rb[q];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; i++)
    {
        int row = row0 + tr * TM + i;
        if (row >= gEnd) continue;
#pragma unroll
        for (int j = 0; j < TN; j++)
        {
            int col = col0 + tc * TN + j;
            if (col < N) p.store(g, row, col, acc[i][j]);
        }
    }
}

// w[g, k, n] = sum over g's rows r of A(r, k) C(r, n), stored through the policy. P supplies: float a(r, k),
// float c(r, n), store(g, k, n, v).
template <int BK, int BN, int TK, int TN, int GG_KC, class P>
__device__ __forceinline__ void gg_wgrad_core(const P& p, const int* __restrict__ ends, int endsFloat, int M, int K,
    int N, int G)
{
    constexpr int TX = BN / TN;
    constexpr int LA = GG_KC * BK / 256;
    constexpr int LC = GG_KC * BN / 256;
    __shared__ __align__(16) float sa[2][GG_KC][BK + 4];
    __shared__ __align__(16) float sc[2][GG_KC][BN + 4];
    const int g = blockIdx.x;
    const int k0 = blockIdx.y * BK, n0 = blockIdx.z * BN;
    const int tid = threadIdx.x;
    const int tr = tid / TX, tc = tid % TX;
    int gs = 0, ge = 0;
    for (int i = 0; i <= g; i++) { gs = ge; ge = gg_end(ends, endsFloat, i, ge, M); }
    float acc[TK][TN];
#pragma unroll
    for (int i = 0; i < TK; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0.0f;
    float ra[LA], rc[LC];
    const int nr = (ge - gs + GG_KC - 1) / GG_KC;
    for (int s = -1; s < nr; s++)
    {
        if (s + 1 < nr)
        {
            const int r0 = gs + (s + 1) * GG_KC;
#pragma unroll
            for (int q = 0; q < LA; q++)
            {
                int idx = tid + q * 256;
                int row = r0 + idx / BK, kc = k0 + idx % BK;
                ra[q] = (row < ge && kc < K) ? p.a(row, kc) : 0.0f;
            }
#pragma unroll
            for (int q = 0; q < LC; q++)
            {
                int idx = tid + q * 256;
                int row = r0 + idx / BN, nc = n0 + idx % BN;
                rc[q] = (row < ge && nc < N) ? p.c(row, nc) : 0.0f;
            }
        }
        if (s >= 0)
        {
            const int cur = s & 1;
            // The group's last slice stops at its last row (see the forward's kEnd).
            const int rEnd = min(GG_KC, ge - gs - s * GG_KC);
#pragma unroll
            for (int rr = 0; rr < GG_KC; rr++)
            {
                if (rr >= rEnd) break;
                float av[TK], cv[TN];
#pragma unroll
                for (int i = 0; i < TK; i++) av[i] = sa[cur][rr][tr * TK + i];
#pragma unroll
                for (int j = 0; j < TN; j++) cv[j] = sc[cur][rr][tc * TN + j];
#pragma unroll
                for (int i = 0; i < TK; i++)
#pragma unroll
                    for (int j = 0; j < TN; j++) acc[i][j] = __fmaf_rn(av[i], cv[j], acc[i][j]);
            }
        }
        if (s + 1 < nr)
        {
            const int nxt = (s + 1) & 1;
#pragma unroll
            for (int q = 0; q < LA; q++)
            {
                int idx = tid + q * 256;
                sa[nxt][idx / BK][idx % BK] = ra[q];
            }
#pragma unroll
            for (int q = 0; q < LC; q++)
            {
                int idx = tid + q * 256;
                sc[nxt][idx / BN][idx % BN] = rc[q];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TK; i++)
    {
        int k = k0 + tr * TK + i;
        if (k >= K) continue;
#pragma unroll
        for (int j = 0; j < TN; j++)
        {
            int n = n0 + tc * TN + j;
            if (n < N) p.store(g, k, n, acc[i][j]);
        }
    }
}

// The plain grouped GEMM's policies: a (optionally gathered by gidx), b ([G, K, N] or transB [G, N, K]), bias, ReLU.
struct GgPlainRows
{
    typedef long Row;
    const float* __restrict__ A; const float* __restrict__ B; float* __restrict__ Y; const float* __restrict__ bias;
    const float* __restrict__ gidx;
    int N, K, aRows, transB, biasMode, act;
    __device__ __forceinline__ Row row(int r) const { return gg_src(gidx, r, aRows) * K; }
    __device__ __forceinline__ float a(Row s, int k) const { return A[s + k]; }
    __device__ __forceinline__ float b(int g, int k, int n) const
    { return transB ? B[((long)g * N + n) * K + k] : B[((long)g * K + k) * N + n]; }
    __device__ __forceinline__ void store(int g, int r, int n, float v) const
    {
        if (biasMode == 1) v += bias[n];
        else if (biasMode == 2) v += bias[(long)g * N + n];
        if (act == 1 && v < 0.0f) v = 0.0f; // NaN passes through, as in the portable epilogue
        Y[(long)r * N + n] = v;
    }
    __device__ __forceinline__ void zero(int r, int n) const { Y[(long)r * N + n] = 0.0f; }
};

struct GgPlainWgrad
{
    const float* __restrict__ A; const float* __restrict__ C; float* __restrict__ W; const float* __restrict__ gidx;
    int K, N, aRows;
    __device__ __forceinline__ float a(int r, int k) const { return A[gg_src(gidx, r, aRows) * K + k]; }
    __device__ __forceinline__ float c(int r, int n) const { return C[(long)r * N + n]; }
    __device__ __forceinline__ void store(int g, int k, int n, float v) const { W[((long)g * K + k) * N + n] = v; }
};

template <int BM, int BN, int TM, int TN, int GG_KC>
__device__ __forceinline__ void gg_rows(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y,
    const int* __restrict__ ends, const float* __restrict__ bias, int M, int N, int K, int G, int transB, int biasMode,
    int endsFloat, const float* __restrict__ gidx, int aRows, int act)
{
    GgPlainRows p{a, b, y, bias, gidx, N, K, aRows, transB, biasMode, act};
    gg_rows_core<BM, BN, TM, TN, GG_KC>(p, ends, endsFloat, M, N, K, G);
}

template <int BK, int BN, int TK, int TN, int GG_KC>
__device__ __forceinline__ void gg_wgrad(const float* __restrict__ a, const float* __restrict__ c, float* __restrict__ w,
    const int* __restrict__ ends, int M, int K, int N, int G, int endsFloat, const float* __restrict__ gidx, int aRows)
{
    GgPlainWgrad p{a, c, w, gidx, K, N, aRows};
    gg_wgrad_core<BK, BN, TK, TN, GG_KC>(p, ends, endsFloat, M, K, N, G);
}
";
}
