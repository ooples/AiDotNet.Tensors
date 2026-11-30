// Copyright (c) CrowdTrainer LLC. All rights reserved.
// WMMA GEMM for RDNA3 / RDNA3.5 (gfx11) and RDNA4 (gfx12) (#1747 step E).
namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

/// <summary>
/// The WMMA GEMM: <c>C = alpha * A * B + beta * C</c>, A [M x K] and B [K x N] row-major FP16 or BF16 (16-bit patterns),
/// C [M x N] FP32, FP32 accumulate.
/// </summary>
/// <remarks>
/// <para>128 threads = 4 wave32 waves in a 2 x 2 grid over a 64 x 64 workgroup tile; each wave owns 32 x 32 as four
/// 16 x 16 WMMA blocks. K is staged 32 deep in double-buffered LDS (A row-major, B transposed).</para>
/// <para>Register layouts, lane l of 32 (AMD RDNA3 / RDNA4 ISA, v_wmma_f32_16x16x16_{f16,bf16}):</para>
/// <list type="bullet">
/// <item>gfx11: A operand = 16 halves <c>A[l % 16][0..15]</c> (lanes 16-31 repeat lanes 0-15), B = <c>B^T[l % 16][0..15]</c>,
/// accumulator item i (0..7) = <c>D[2 i + l / 16][l % 16]</c>.</item>
/// <item>gfx12: A operand = 8 halves <c>A[l % 16][8 (l / 16) + j]</c>, B likewise over B^T, accumulator item i =
/// <c>D[8 (l / 16) + i][l % 16]</c>.</item>
/// </list>
/// <para>Validated by clang (gfx1100 / gfx1201 emit v_wmma) and a lane-level emulation of those layouts; not yet run on
/// RDNA3 / RDNA4 hardware.</para>
/// </remarks>
internal static class HipWmmaKernel
{
    internal const string ModuleName = "wmma_gemm";
    internal const string F16 = "wmma_gemm_f16";
    internal const string BF16 = "wmma_gemm_bf16";
    internal const int Tile = 64;
    internal const int BlockSize = 128;

    internal static string[] GetKernelNames() => new[] { F16, BF16 };

    /// <summary>RDNA3 (incl. RDNA3.5) and RDNA4 have WMMA.</summary>
    internal static bool Supports(AmdGpuArchitecture architecture) =>
        architecture is AmdGpuArchitecture.RDNA3 or AmdGpuArchitecture.RDNA4;

    internal static string GetSource() => @"
// ===========================================================================
// WMMA GEMM (RDNA3 gfx11, RDNA4 gfx12), wave32. C = alpha * A * B + beta * C; A, B FP16 or BF16 bits; C FP32.
// gfx11, lane l of 32: a = A[l % 16][k0 .. k0+15] (lanes 16-31 replicate 0-15), b = B^T[l % 16][k0 ..], d[i] = D[2i + l/16][l % 16]
// gfx12, lane l of 32: a = A[l % 16][k0 + 8 (l/16) + j], j < 8, b likewise over B^T,       d[i] = D[8 (l/16) + i][l % 16]
// ===========================================================================

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define AIDN_WM_GFX11 1
#endif
#if defined(__gfx1200__) || defined(__gfx1201__)
#define AIDN_WM_GFX12 1
#endif

#define WM_BLOCK 128
#define WM_WAVE 32
#define WM_TILE 64
#define WM_BK 32
#define WM_LD 40

typedef float aidn_wm_v8f __attribute__((ext_vector_type(8)));
typedef _Float16 aidn_wm_v16h __attribute__((ext_vector_type(16)));
typedef _Float16 aidn_wm_v8h __attribute__((ext_vector_type(8)));
typedef short aidn_wm_v16s __attribute__((ext_vector_type(16)));
typedef short aidn_wm_v8s __attribute__((ext_vector_type(8)));

// Row of accumulator item i of lane l within a 16 x 16 block.
__device__ __forceinline__ int aidn_wm_row(int i, int lane)
{
#ifdef AIDN_WM_GFX12
    return 8 * (lane / 16) + i;
#else
    return 2 * i + lane / 16;
#endif
}

template <class T>
__device__ __forceinline__ void aidn_wm_scalar_step(aidn_wm_v8f& acc, const typename T::S* a, const typename T::S* b,
    int lane, int kk)
{
    for (int i = 0; i < 8; i++) {
        const typename T::S* ar = a + aidn_wm_row(i, lane) * WM_LD + kk;
        const typename T::S* bc = b + (lane % 16) * WM_LD + kk;
        float s = 0.0f;
        for (int k = 0; k < 16; k++) s += T::value(ar[k]) * T::value(bc[k]);
        acc[i] += s;
    }
}

struct aidn_wm_f16 {
    typedef _Float16 S;
    static __device__ __forceinline__ S load(const unsigned short* p, long long i) { return __builtin_bit_cast(_Float16, p[i]); }
    static __device__ __forceinline__ S zero() { return (_Float16)0.0f; }
    static __device__ __forceinline__ float value(S v) { return (float)v; }
    static __device__ __forceinline__ void step(aidn_wm_v8f& acc, const S* a, const S* b, int lane, int kk)
    {
#if defined(AIDN_WM_GFX11)
        const int o = (lane % 16) * WM_LD + kk;
        aidn_wm_v16h av, bv;
        for (int j = 0; j < 16; j++) { av[j] = a[o + j]; bv[j] = b[o + j]; }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av, bv, acc);
#elif defined(AIDN_WM_GFX12)
        const int o = (lane % 16) * WM_LD + kk + 8 * (lane / 16);
        aidn_wm_v8h av, bv;
        for (int j = 0; j < 8; j++) { av[j] = a[o + j]; bv[j] = b[o + j]; }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc);
#else
        aidn_wm_scalar_step<aidn_wm_f16>(acc, a, b, lane, kk);
#endif
    }
};

struct aidn_wm_bf16 {
    typedef unsigned short S;
    static __device__ __forceinline__ S load(const unsigned short* p, long long i) { return p[i]; }
    static __device__ __forceinline__ S zero() { return (unsigned short)0; }
    static __device__ __forceinline__ float value(S v) { return __builtin_bit_cast(float, (unsigned int)v << 16); }
    static __device__ __forceinline__ void step(aidn_wm_v8f& acc, const S* a, const S* b, int lane, int kk)
    {
#if defined(AIDN_WM_GFX11)
        const int o = (lane % 16) * WM_LD + kk;
        aidn_wm_v16s av, bv;
        for (int j = 0; j < 16; j++) { av[j] = (short)a[o + j]; bv[j] = (short)b[o + j]; }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av, bv, acc);
#elif defined(AIDN_WM_GFX12)
        const int o = (lane % 16) * WM_LD + kk + 8 * (lane / 16);
        aidn_wm_v8s av, bv;
        for (int j = 0; j < 8; j++) { av[j] = (short)a[o + j]; bv[j] = (short)b[o + j]; }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, acc);
#else
        aidn_wm_scalar_step<aidn_wm_bf16>(acc, a, b, lane, kk);
#endif
    }
};

template <class T>
__device__ __forceinline__ void aidn_wm_fetch(const unsigned short* __restrict__ A, const unsigned short* __restrict__ B,
    typename T::S* ra, typename T::S* rb, int M, int N, int K, int row0, int col0, int k0, int tid)
{
    #pragma unroll
    for (int i = 0; i < (WM_TILE * WM_BK) / WM_BLOCK; i++) {
        const int idx = tid + i * WM_BLOCK;
        const int gr = row0 + idx / WM_BK;
        const int gk = k0 + idx % WM_BK;
        ra[i] = (gr < M && gk < K) ? T::load(A, (long long)gr * K + gk) : T::zero();
    }
    #pragma unroll
    for (int i = 0; i < (WM_TILE * WM_BK) / WM_BLOCK; i++) {
        const int idx = tid + i * WM_BLOCK;
        const int gk = k0 + idx / WM_TILE;
        const int gc = col0 + idx % WM_TILE;
        rb[i] = (gk < K && gc < N) ? T::load(B, (long long)gk * N + gc) : T::zero();
    }
}

template <class T>
__device__ __forceinline__ void aidn_wm_stage(typename T::S* as, typename T::S* bs, const typename T::S* ra,
    const typename T::S* rb, int tid)
{
    #pragma unroll
    for (int i = 0; i < (WM_TILE * WM_BK) / WM_BLOCK; i++) {
        const int idx = tid + i * WM_BLOCK;
        as[(idx / WM_BK) * WM_LD + idx % WM_BK] = ra[i];
    }
    #pragma unroll
    for (int i = 0; i < (WM_TILE * WM_BK) / WM_BLOCK; i++) {
        const int idx = tid + i * WM_BLOCK;
        bs[(idx % WM_TILE) * WM_LD + idx / WM_TILE] = rb[i];
    }
}

template <class T>
__device__ __forceinline__ void aidn_wm_gemm(const unsigned short* __restrict__ A, const unsigned short* __restrict__ B,
    float* __restrict__ C, int M, int N, int K, float alpha, float beta)
{
    typedef typename T::S S;
    __shared__ S As[2][WM_TILE * WM_LD];
    __shared__ S Bs[2][WM_TILE * WM_LD];

    const int tid = threadIdx.x;
    const int wave = tid / WM_WAVE;
    const int lane = tid % WM_WAVE;
    const int row0 = blockIdx.x * WM_TILE;
    const int col0 = blockIdx.y * WM_TILE;
    const int waveRow = (wave / 2) * 32;
    const int waveCol = (wave % 2) * 32;
    const int tiles = (K + WM_BK - 1) / WM_BK;

    aidn_wm_v8f acc[2][2];
    #pragma unroll
    for (int fm = 0; fm < 2; fm++)
        #pragma unroll
        for (int fn = 0; fn < 2; fn++)
            #pragma unroll
            for (int i = 0; i < 8; i++) acc[fm][fn][i] = 0.0f;

    S ra[(WM_TILE * WM_BK) / WM_BLOCK];
    S rb[(WM_TILE * WM_BK) / WM_BLOCK];
    if (tiles > 0) {
        aidn_wm_fetch<T>(A, B, ra, rb, M, N, K, row0, col0, 0, tid);
        aidn_wm_stage<T>(As[0], Bs[0], ra, rb, tid);
    }
    __syncthreads();

    for (int t = 0; t < tiles; t++) {
        const int buf = t & 1;
        if (t + 1 < tiles) aidn_wm_fetch<T>(A, B, ra, rb, M, N, K, row0, col0, (t + 1) * WM_BK, tid);
        #pragma unroll
        for (int kk = 0; kk < WM_BK; kk += 16)
            #pragma unroll
            for (int fm = 0; fm < 2; fm++)
                #pragma unroll
                for (int fn = 0; fn < 2; fn++)
                    T::step(acc[fm][fn], As[buf] + (waveRow + fm * 16) * WM_LD, Bs[buf] + (waveCol + fn * 16) * WM_LD, lane, kk);
        if (t + 1 < tiles) aidn_wm_stage<T>(As[buf ^ 1], Bs[buf ^ 1], ra, rb, tid);
        __syncthreads();
    }

    #pragma unroll
    for (int fm = 0; fm < 2; fm++)
        #pragma unroll
        for (int fn = 0; fn < 2; fn++)
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const int gr = row0 + waveRow + fm * 16 + aidn_wm_row(i, lane);
                const int gc = col0 + waveCol + fn * 16 + lane % 16;
                if (gr < M && gc < N) {
                    const long long o = (long long)gr * N + gc;
                    const float v = acc[fm][fn][i];
                    C[o] = beta == 0.0f ? alpha * v : alpha * v + beta * C[o];
                }
            }
}

extern ""C"" __global__ void __launch_bounds__(WM_BLOCK) wmma_gemm_f16(const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B, float* __restrict__ C, int M, int N, int K, float alpha, float beta)
{
    aidn_wm_gemm<aidn_wm_f16>(A, B, C, M, N, K, alpha, beta);
}

extern ""C"" __global__ void __launch_bounds__(WM_BLOCK) wmma_gemm_bf16(const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B, float* __restrict__ C, int M, int N, int K, float alpha, float beta)
{
    aidn_wm_gemm<aidn_wm_bf16>(A, B, C, M, N, K, alpha, beta);
}
";
}
