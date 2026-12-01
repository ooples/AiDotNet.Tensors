// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Matrix-core MoE grouped GEMMs and fused-attention forward for CDNA (#1747 step F).
namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

/// <summary>
/// MFMA versions of the fused MoE layer's two forward grouped GEMMs and of the fused attention forward, FP32 in and out
/// (v_mfma_f32_32x32x2f32: FP32 products, FP32 accumulate), so they meet the same FP32 parity bound as the portable
/// kernels they replace on CDNA.
/// </summary>
/// <remarks>
/// <para><c>moe_up_mfma</c> / <c>moe_down_mfma</c> take exactly the arguments, launch geometry (one 256-thread group per
/// 64 x 64 output tile, <c>tileBase</c> chunking) and semantics of <see cref="MoeKernelTemplate.Up"/> and
/// <see cref="MoeKernelTemplate.Down"/>: rows grouped by expert through <c>ends</c>, a row tile that straddles experts
/// runs once per expert, the A rows of the other experts zeroed (they add exact zeros for finite weights).</para>
/// <para><c>mfma_attention_fwd_dN</c> (head dim up to 32 N): one wave per 32 query rows of one (batch, head); scores
/// <c>(q * scale) . k</c> as a 32 x 32 MFMA block per 32 keys, optional soft-cap, causal offset and broadcast int32 mask
/// exactly as <c>fa_p_lse</c> / <c>fa_p_out</c>, online softmax, <c>P V</c> on MFMA, <c>lse</c> = -inf and o = 0 for a
/// row with no allowed key. The backward stays on the portable kernels (it reads o and lse).</para>
/// <para>On targets without MFMA the same files compile a scalar body with identical output ownership (never selected
/// there). Validated by clang and the lane-level emulation (scripts/ci/hip-emu); not yet run on CDNA hardware.</para>
/// </remarks>
internal static class HipMatrixCoreMoeAttentionKernels
{
    internal const string ModuleName = "matrix_core_moe_attention";
    internal const string MoeUp = "moe_up_mfma";
    internal const string MoeDown = "moe_down_mfma";
    internal const int AttentionRows = 32;
    internal const int AttentionBlock = 64;
    internal const int MaxAttentionHeadDim = 128;

    /// <summary>The attention kernel for <paramref name="headDim"/> (1..128).</summary>
    internal static string AttentionKernel(int headDim) =>
        headDim switch
        {
            <= 0 or > MaxAttentionHeadDim => throw new System.ArgumentOutOfRangeException(nameof(headDim)),
            <= 32 => "mfma_attention_fwd_d32",
            <= 64 => "mfma_attention_fwd_d64",
            <= 96 => "mfma_attention_fwd_d96",
            _ => "mfma_attention_fwd_d128",
        };

    internal static string[] GetKernelNames() => new[]
    {
        MoeUp, MoeDown, "mfma_attention_fwd_d32", "mfma_attention_fwd_d64", "mfma_attention_fwd_d96", "mfma_attention_fwd_d128",
    };

    internal static string GetSource() => @"
#if defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || \
    defined(__gfx942__) || defined(__gfx950__)
#define AIDN_MC_MFMA 1
#endif

typedef float aidn_mc_v16f __attribute__((ext_vector_type(16)));

// 32 x 32 MFMA accumulator layout: item i of lane l holds D[8 (i / 4) + 4 (l / 32) + i % 4][l % 32].
__device__ __forceinline__ int aidn_mc_row(int i, int lane)
{
    return 8 * (i / 4) + 4 * (lane / 32) + (i % 4);
}

// acc += A[32 x K] * B[K x 32]; A row-major in LDS (lda), B given transposed (bt[n][k], ldb). K even.
__device__ __forceinline__ void aidn_mc_mma_nt(aidn_mc_v16f& acc, const float* a, int lda, const float* bt, int ldb,
    int k, int lane)
{
#ifdef AIDN_MC_MFMA
    for (int kk = 0; kk < k; kk += 2)
        acc = __builtin_amdgcn_mfma_f32_32x32x2f32(a[(lane % 32) * lda + kk + lane / 32],
            bt[(lane % 32) * ldb + kk + lane / 32], acc, 0, 0, 0);
#else
    for (int i = 0; i < 16; i++) {
        float s = 0.0f;
        for (int kk = 0; kk < k; kk++) s += a[aidn_mc_row(i, lane) * lda + kk] * bt[(lane % 32) * ldb + kk];
        acc[i] += s;
    }
#endif
}

// acc += A[32 x K] * B[K x 32]; A row-major (lda), B row-major (b[k][n], ldb). K even.
__device__ __forceinline__ void aidn_mc_mma_nn(aidn_mc_v16f& acc, const float* a, int lda, const float* b, int ldb,
    int k, int lane)
{
#ifdef AIDN_MC_MFMA
    for (int kk = 0; kk < k; kk += 2)
        acc = __builtin_amdgcn_mfma_f32_32x32x2f32(a[(lane % 32) * lda + kk + lane / 32],
            b[(kk + lane / 32) * ldb + lane % 32], acc, 0, 0, 0);
#else
    for (int i = 0; i < 16; i++) {
        float s = 0.0f;
        for (int kk = 0; kk < k; kk++) s += a[aidn_mc_row(i, lane) * lda + kk] * b[kk * ldb + lane % 32];
        acc[i] += s;
    }
#endif
}

// ---- MoE grouped GEMMs (MoeKernelTemplate.Up / Down on matrix cores) --------------------------------------------
// One 256-thread group (4 waves, 2 x 2 blocks of 32 x 32) per 64 x 64 tile t = blockIdx.x + tileBase.
// Each expert pass starts from a zero accumulator and stores only its own rows: the MFMA runs over the whole tile,
// and the other experts' rows (staged as zeros) would pick up 0 * a non-finite weight as NaN.
#define AIDN_MC_MOE_BODY(LOAD_A, LOAD_B, STORE) \
    __shared__ float As[64 * 17]; \
    __shared__ float Bs[64 * 17]; \
    const int tid = threadIdx.x; \
    const int wave = tid / 64; \
    const int lane = tid % 64; \
    const int t = (int)blockIdx.x + tileBase; \
    const int rt = t / tilesN; \
    const int row0 = rt * 64, col0 = (t - rt * tilesN) * 64; \
    const int rowHi = row0 + 64 < M ? row0 + 64 : M; \
    const int waveRow = (wave / 2) * 32, waveCol = (wave % 2) * 32; \
    aidn_mc_v16f acc; \
    int lo = 0, hi = G; \
    while (lo < hi) { \
        const int mid = (lo + hi) / 2; \
        if ((int)(ends[mid]) > row0) hi = mid; else lo = mid + 1; \
    } \
    for (int g = lo; g < G; g++) { \
        const int gs = g == 0 ? 0 : (int)(ends[g - 1]); \
        if (gs >= rowHi) break; \
        const int ge = (int)(ends[g]); \
        const int r0 = gs > row0 ? gs : row0; \
        const int r1 = ge < rowHi ? ge : rowHi; \
        if (r1 <= r0) continue; \
        for (int i = 0; i < 16; i++) acc[i] = 0.0f; \
        for (int k0 = 0; k0 < Kd; k0 += 16) { \
            for (int q = 0; q < 4; q++) { \
                const int idx = tid + q * 256; \
                const int ar = idx / 16, ak = idx % 16; \
                const int arow = row0 + ar, acol = k0 + ak; \
                As[ar * 17 + ak] = (arow >= r0 && arow < r1 && acol < Kd) ? (LOAD_A) : 0.0f; \
                const int bk = idx / 64, bc = idx % 64; \
                const int bcol = col0 + bc, brow = k0 + bk; \
                Bs[bc * 17 + bk] = (bcol < N && brow < Kd) ? (LOAD_B) : 0.0f; \
            } \
            __syncthreads(); \
            aidn_mc_mma_nt(acc, As + waveRow * 17, 17, Bs + waveCol * 17, 17, 16, lane); \
            __syncthreads(); \
        } \
        for (int i = 0; i < 16; i++) { \
            const int row = row0 + waveRow + aidn_mc_row(i, lane); \
            const int col = col0 + waveCol + lane % 32; \
            if (row >= r0 && row < r1 && col < N) { \
                const float v = acc[i]; \
                STORE; \
            } \
        } \
    }

extern ""C"" __global__ void __launch_bounds__(256) moe_up_mfma(const float* __restrict__ xin,
    const float* __restrict__ perm, const float* __restrict__ w1, const float* __restrict__ w3,
    const float* __restrict__ ends, float* __restrict__ h13, int M, int N, int Kd, int G, int tilesN, int tileBase,
    int TOPK, int F)
{
    AIDN_MC_MOE_BODY(xin[((int)(perm[arow]) / TOPK) * Kd + acol],
        bcol < F ? w1[(g * Kd + brow) * F + bcol] : w3[(g * Kd + brow) * F + bcol - F],
        h13[row * (2 * F) + col] = v)
}

extern ""C"" __global__ void __launch_bounds__(256) moe_down_mfma(const float* __restrict__ h13,
    const float* __restrict__ w2, const float* __restrict__ ends, float* __restrict__ o, int M, int N, int Kd, int G,
    int tilesN, int tileBase, int TOPK, int F)
{
    AIDN_MC_MOE_BODY((h13[arow * (2 * F) + acol] / (1.0f + expf(-h13[arow * (2 * F) + acol]))) * h13[arow * (2 * F) + F + acol],
        w2[(g * Kd + brow) * N + bcol],
        o[row * N + col] = v)
}

// ---- fused attention forward ----------------------------------------------------------------------------------
// One wave (64 lanes) per 32 query rows of one (batch, head): grid (ceil(Sq / 32), B * H).
template <int DB>
__device__ __forceinline__ void aidn_mc_attention(const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const int* __restrict__ mask, float* __restrict__ o, float* __restrict__ lse,
    int H, int Sq, int Sk, int D,
    long long qb, long long qh, long long qr, long long kb, long long kh, long long kr,
    long long vb, long long vh, long long vr, long long ob, long long oh, long long orw,
    long long mb, long long mh, long long mi, long long mj,
    float scale, float cap, int causal, int coff, int hasMask)
{
    const int DP = DB * 32;
    const int LD = DB * 32 + 1;
    __shared__ float Qs[32 * (DB * 32 + 1)];
    __shared__ float Ks[32 * (DB * 32 + 1)];
    __shared__ float Vs[32 * (DB * 32 + 1)];
    __shared__ float Ss[32 * 33];
    __shared__ float rowM[32];
    __shared__ float rowL[32];
    __shared__ float rowA[32];

    const int lane = threadIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh % H;
    const int i0 = blockIdx.x * 32;
    const float NEG_INF = -__builtin_inff();

    for (int idx = lane; idx < 32 * DP; idx += 64) {
        const int r = idx / DP, d = idx % DP, i = i0 + r;
        Qs[r * LD + d] = (i < Sq && d < D) ? q[b * qb + h * qh + i * qr + d] * scale : 0.0f;
    }
    if (lane < 32) { rowM[lane] = NEG_INF; rowL[lane] = 0.0f; }

    aidn_mc_v16f acc[DB];
    for (int db = 0; db < DB; db++)
        for (int it = 0; it < 16; it++) acc[db][it] = 0.0f;

    // Keys past the last row's causal limit are masked for every row of the block.
    int jEnd = Sk;
    if (causal != 0) {
        const long long lim = (long long)(i0 + 31 < Sq - 1 ? i0 + 31 : Sq - 1) + coff + 1;
        jEnd = lim < 0 ? 0 : (lim < Sk ? (int)lim : Sk);
    }
    __syncthreads();

    for (int j0 = 0; j0 < jEnd; j0 += 32) {
        for (int idx = lane; idx < 32 * DP; idx += 64) {
            const int r = idx / DP, d = idx % DP, j = j0 + r;
            const bool in = j < Sk && d < D;
            Ks[r * LD + d] = in ? k[b * kb + h * kh + j * kr + d] : 0.0f;
            Vs[r * LD + d] = in ? v[b * vb + h * vh + j * vr + d] : 0.0f;
        }
        __syncthreads();

        aidn_mc_v16f s;
        for (int it = 0; it < 16; it++) s[it] = 0.0f;
        aidn_mc_mma_nt(s, Qs, LD, Ks, LD, DP, lane);
        for (int it = 0; it < 16; it++) {
            const int r = aidn_mc_row(it, lane), c = lane % 32;
            const int i = i0 + r, j = j0 + c;
            float val = s[it];
            if (cap > 0.0f) val = cap * tanhf(val / cap);
            const bool allowed = i < Sq && j < Sk && !(causal != 0 && j > i + coff)
                && !(hasMask != 0 && mask[b * mb + h * mh + i * mi + j * mj] == 0);
            Ss[r * 33 + c] = allowed ? val : NEG_INF;
        }
        __syncthreads();

        if (lane < 32) {
            const int r = lane;
            const float mOld = rowM[r];
            float mx = mOld;
            for (int c = 0; c < 32; c++) mx = Ss[r * 33 + c] > mx ? Ss[r * 33 + c] : mx;
            const float alpha = mx == NEG_INF ? 1.0f : expf(mOld - mx);
            float sum = 0.0f;
            for (int c = 0; c < 32; c++) {
                const float x = Ss[r * 33 + c];
                const float p = x == NEG_INF ? 0.0f : expf(x - mx);
                Ss[r * 33 + c] = p;
                sum += p;
            }
            rowL[r] = rowL[r] * alpha + sum;
            rowM[r] = mx;
            rowA[r] = alpha;
        }
        __syncthreads();

        for (int db = 0; db < DB; db++) {
            for (int it = 0; it < 16; it++) acc[db][it] *= rowA[aidn_mc_row(it, lane)];
            aidn_mc_mma_nn(acc[db], Ss, 33, Vs + db * 32, LD, 32, lane);
        }
        __syncthreads();
    }

    for (int db = 0; db < DB; db++)
        for (int it = 0; it < 16; it++) {
            const int r = aidn_mc_row(it, lane), d = db * 32 + lane % 32, i = i0 + r;
            if (i < Sq && d < D) {
                const float l = rowL[r];
                o[b * ob + h * oh + i * orw + d] = l > 0.0f ? acc[db][it] / l : 0.0f;
            }
        }
    if (lane < 32 && i0 + lane < Sq) {
        const float l = rowL[lane];
        lse[(long long)bh * Sq + i0 + lane] = l > 0.0f ? rowM[lane] + logf(l) : NEG_INF;
    }
}

#define AIDN_MC_ATTENTION_KERNEL(NAME, DB) \
extern ""C"" __global__ void __launch_bounds__(64) NAME(const float* __restrict__ q, const float* __restrict__ k, \
    const float* __restrict__ v, const int* __restrict__ mask, float* __restrict__ o, float* __restrict__ lse, \
    int H, int Sq, int Sk, int D, \
    long long qb, long long qh, long long qr, long long kb, long long kh, long long kr, \
    long long vb, long long vh, long long vr, long long ob, long long oh, long long orw, \
    long long mb, long long mh, long long mi, long long mj, \
    float scale, float cap, int causal, int coff, int hasMask) \
{ \
    aidn_mc_attention<DB>(q, k, v, mask, o, lse, H, Sq, Sk, D, qb, qh, qr, kb, kh, kr, vb, vh, vr, ob, oh, orw, \
        mb, mh, mi, mj, scale, cap, causal, coff, hasMask); \
}

AIDN_MC_ATTENTION_KERNEL(mfma_attention_fwd_d32, 1)
AIDN_MC_ATTENTION_KERNEL(mfma_attention_fwd_d64, 2)
AIDN_MC_ATTENTION_KERNEL(mfma_attention_fwd_d96, 3)
AIDN_MC_ATTENTION_KERNEL(mfma_attention_fwd_d128, 4)
";
}
