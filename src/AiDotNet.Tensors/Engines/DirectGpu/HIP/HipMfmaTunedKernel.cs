// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Tuned MFMA GEMM for CDNA (#1747 steps C and D): FP32, FP16, BF16 and FP8 operands, FP32 accumulate.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

/// <summary>Operand element type of a matrix-core GEMM.</summary>
internal enum MatrixCoreGemmInput
{
    /// <summary>FP32 operands (CDNA: v_mfma_f32_32x32x2f32; products exact in FP32).</summary>
    Float32,

    /// <summary>IEEE FP16 operands, given as their 16-bit patterns.</summary>
    Float16,

    /// <summary>BF16 operands, given as their 16-bit patterns.</summary>
    BFloat16,

    /// <summary>
    /// FP8 E4M3 operands in the device's native encoding (<see cref="HipMatrixCoreNumerics.NativeFp8Format"/>): E4M3FNUZ
    /// on gfx940/941/942, OCP E4M3FN on gfx950. A per-tensor scale is folded into alpha.
    /// </summary>
    Float8E4M3,
}

/// <summary>How one tuned-GEMM call is launched: the workgroup tile, the K split and the grid.</summary>
internal readonly struct MfmaTunedGemmPlan
{
    internal MfmaTunedGemmPlan(string kernel, int tile, int splits, int kChunk, int tilesM, int tilesN)
    {
        Kernel = kernel;
        Tile = tile;
        Splits = splits;
        KChunk = kChunk;
        TilesM = tilesM;
        TilesN = tilesN;
    }

    /// <summary>Kernel name in <see cref="HipMfmaTunedKernel.GetSource"/>.</summary>
    internal string Kernel { get; }

    /// <summary>Workgroup output tile edge (128 or 64).</summary>
    internal int Tile { get; }

    /// <summary>K splits (grid y). Above 1 the partial products go to a workspace that
    /// <c>mfma_splitk_reduce</c> sums in split order: deterministic, no atomics.</summary>
    internal int Splits { get; }

    /// <summary>K extent of one split, a multiple of the kernel's K tile.</summary>
    internal int KChunk { get; }

    internal int TilesM { get; }
    internal int TilesN { get; }

    /// <summary>Grid x: one workgroup per output tile (the kernel maps it through the XCD and group-M swizzles).</summary>
    internal int GridX => TilesM * TilesN;
}

/// <summary>
/// The tuned MFMA GEMM: <c>C = alpha * A * B + beta * C</c>, A [M x K] and B [K x N] row-major, C [M x N] FP32.
/// </summary>
/// <remarks>
/// <para>Shape tiers: a 128 x 128 workgroup tile (each of the 4 waves owns 64 x 64, four 32 x 32 MFMA blocks) when the
/// big tiles alone fill the GPU, else 64 x 64 (one block per wave). LDS is double-buffered: the next K tile is fetched
/// from global memory into registers while the MFMAs run on the current buffer, one barrier per K tile.</para>
/// <para>Split-K: when the output tiles leave compute units idle and K is deep, grid y splits K; each split writes its
/// partial product to a workspace and <c>mfma_splitk_reduce</c> sums the splits in index order, so every run gives the
/// same bits (no atomics, the library's determinism default).</para>
/// <para>XCD swizzle: MI300 / MI350 hand workgroups to their XCDs round-robin; the kernel remaps the workgroup id so each
/// XCD works on a contiguous range of tiles (its own L2), then orders tiles in groups of 8 tile rows for L2 reuse.</para>
/// <para>Register layouts are AMD's documented 32 x 32 single-block layouts (see <see cref="HipMfmaKernel"/>):
/// for lane l the A operand holds <c>A[l % 32][kk + V * (l / 32) + j]</c>, j &lt; V, with V = 1 (FP32), 4 (FP16, BF16)
/// or 8 (FP8), the B operand the same over <c>B^T</c>, and accumulator item i is
/// <c>D[8 * (i / 4) + 4 * (l / 32) + i % 4][l % 32]</c>. Validated offline (clang for every CDNA target and a lane-level
/// emulation of those layouts, scripts/ci/hip-emu); not yet run on MI300 / MI350 hardware.</para>
/// <para>Not done here: direct-to-LDS loads (<c>buffer_load ... lds</c>); tuning them needs hardware.</para>
/// </remarks>
internal static class HipMfmaTunedKernel
{
    internal const string ModuleName = "mfma_tuned";
    internal const string SplitKReduce = "mfma_splitk_reduce";
    internal const int BlockSize = 256;
    internal const int MaxSplits = 16;

    /// <summary>K tile of each operand type (the LDS stage depth).</summary>
    internal static int KTile(MatrixCoreGemmInput input) => input switch
    {
        MatrixCoreGemmInput.Float32 => 16,
        MatrixCoreGemmInput.Float16 or MatrixCoreGemmInput.BFloat16 => 32,
        MatrixCoreGemmInput.Float8E4M3 => 64,
        _ => throw new ArgumentOutOfRangeException(nameof(input)),
    };

    internal static string KernelName(MatrixCoreGemmInput input, int tile)
    {
        string type = input switch
        {
            MatrixCoreGemmInput.Float32 => "f32",
            MatrixCoreGemmInput.Float16 => "f16",
            MatrixCoreGemmInput.BFloat16 => "bf16",
            MatrixCoreGemmInput.Float8E4M3 => "fp8",
            _ => throw new ArgumentOutOfRangeException(nameof(input)),
        };
        if (tile != 64 && tile != 128) throw new ArgumentOutOfRangeException(nameof(tile));
        return "mfma_tuned_" + type + "_t" + tile.ToString(System.Globalization.CultureInfo.InvariantCulture);
    }

    /// <summary>Whether <paramref name="architecture"/> runs <paramref name="input"/> on matrix cores.</summary>
    internal static bool Supports(AmdGpuArchitecture architecture, MatrixCoreGemmInput input) => input switch
    {
        MatrixCoreGemmInput.Float32 or MatrixCoreGemmInput.Float16 => HipMfmaKernel.SupportsMfma(architecture),
        MatrixCoreGemmInput.BFloat16 => architecture is AmdGpuArchitecture.MI200 or AmdGpuArchitecture.MI300
            or AmdGpuArchitecture.MI350,
        MatrixCoreGemmInput.Float8E4M3 => architecture is AmdGpuArchitecture.MI300 or AmdGpuArchitecture.MI350,
        _ => false,
    };

    /// <summary>
    /// XCDs the hardware dispatches workgroups across: CU count over CUs per XCD (38 on gfx940-942, 32 on gfx950), or
    /// 1 when that does not divide (a partitioned or unknown part; the swizzle is then off, which is only slower).
    /// </summary>
    internal static int XcdCount(string architectureTarget, int computeUnits)
    {
        int perXcd = architectureTarget switch
        {
            "gfx940" or "gfx941" or "gfx942" => 38,
            "gfx950" => 32,
            _ => 0,
        };
        if (perXcd == 0 || computeUnits < perXcd || computeUnits % perXcd != 0) return 1;
        return computeUnits / perXcd;
    }

    /// <summary>The tile tier and K split for one call.</summary>
    internal static MfmaTunedGemmPlan Plan(MatrixCoreGemmInput input, int m, int n, int k, int computeUnits)
    {
        if (m <= 0 || n <= 0 || k <= 0) throw new ArgumentOutOfRangeException(nameof(m), "GEMM extents must be positive.");
        int bk = KTile(input);
        int cus = Math.Max(1, computeUnits);
        long tiles128 = (long)CeilDiv(m, 128) * CeilDiv(n, 128);
        int tile = m >= 128 && n >= 128 && tiles128 >= cus ? 128 : 64;
        int tilesM = CeilDiv(m, tile), tilesN = CeilDiv(n, tile);
        long tiles = (long)tilesM * tilesN;

        int splits = 1;
        // Split only when the tiles leave CUs idle and every split still gets at least 4 K tiles.
        if (tiles < cus && k >= 8 * bk)
        {
            long bySpare = cus / tiles;
            long byDepth = k / (4L * bk);
            splits = (int)Math.Max(1, Math.Min(Math.Min(bySpare, byDepth), MaxSplits));
        }

        int kChunk = CeilDiv(CeilDiv(k, splits), bk) * bk;
        splits = CeilDiv(k, kChunk);
        return new MfmaTunedGemmPlan(KernelName(input, tile), tile, splits, kChunk, tilesM, tilesN);
    }

    /// <summary>The XCD swizzle the kernel applies (aidn_tg_xcd_swizzle), for host-side tests of its bijection.</summary>
    internal static int XcdSwizzle(int pid, int total, int numXcd)
    {
        if (numXcd <= 1) return pid;
        int per = (total + numXcd - 1) / numXcd;
        int tall = total % numXcd;
        if (tall == 0) tall = numXcd;
        int xcd = pid % numXcd, local = pid / numXcd;
        return xcd < tall ? xcd * per + local : tall * per + (xcd - tall) * (per - 1) + local;
    }

    /// <summary>
    /// The (split, tile row, tile column) workgroup (<paramref name="bx"/>, <paramref name="by"/>) of a
    /// (tilesM * tilesN) x splits grid computes, as the kernel derives it: the XCD swizzle over the linear workgroup id
    /// of the whole grid (split index included), then the group-M order within the split.
    /// </summary>
    internal static (int Split, int Tm, int Tn) WorkgroupTile(int bx, int by, int tilesM, int tilesN, int splits, int numXcd)
    {
        int tilesTotal = tilesM * tilesN;
        int mapped = XcdSwizzle(by * tilesTotal + bx, tilesTotal * splits, numXcd);
        var (tm, tn) = GroupTile(mapped % tilesTotal, tilesM, tilesN);
        return (mapped / tilesTotal, tm, tn);
    }

    /// <summary>The group-M tile order the kernel applies (aidn_tg_tile).</summary>
    internal static (int Tm, int Tn) GroupTile(int pid, int tilesM, int tilesN)
    {
        const int groupM = 8;
        int inGroup = groupM * tilesN;
        int firstM = pid / inGroup * groupM;
        int rows = Math.Min(tilesM - firstM, groupM);
        return (firstM + pid % inGroup % rows, pid % inGroup / rows);
    }

    internal static string[] GetKernelNames()
    {
        var names = new System.Collections.Generic.List<string>();
        foreach (MatrixCoreGemmInput input in new[]
                 {
                     MatrixCoreGemmInput.Float32, MatrixCoreGemmInput.Float16, MatrixCoreGemmInput.BFloat16,
                     MatrixCoreGemmInput.Float8E4M3,
                 })
        {
            names.Add(KernelName(input, 128));
            names.Add(KernelName(input, 64));
        }

        names.Add(SplitKReduce);
        return names.ToArray();
    }

    private static int CeilDiv(int a, int b) => (a + b - 1) / b;

    internal static string GetSource() => @"
// ===========================================================================
// Tuned MFMA GEMM (CDNA). C = alpha * A * B + beta * C; A [M x K], B [K x N] row-major; C [M x N] FP32.
// 256 threads = 4 waves (2 x 2), each owning (TM/2) x (TN/2) of the TM x TN workgroup tile as 32 x 32 MFMA blocks.
// Layouts (AMD Matrix Instruction Calculator, 32x32 single-block instructions), lane l of 64:
//   A operand: A[l % 32][kk + V * (l / 32) + j], j < V; B operand: B^T[l % 32][kk + V * (l / 32) + j]
//   V = 1 (32x32x2f32), 4 (32x32x8f16, 32x32x8bf16_1k), 8 (32x32x16_fp8_fp8; byte j of the 64-bit operand)
//   accumulator item i (0..15): D[8 * (i / 4) + 4 * (l / 32) + (i % 4)][l % 32]
// ===========================================================================

#if defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || \
    defined(__gfx942__) || defined(__gfx950__)
#define AIDN_TG_MFMA 1
#endif
#if defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__)
#define AIDN_TG_MFMA_BF16 1
#endif
#if defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__)
#define AIDN_TG_MFMA_FP8 1
#endif
#if defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__)
#define AIDN_TG_FP8_FNUZ 1
#endif

#define TG_BLOCK 256
#define TG_WAVE 64
#define TG_GROUP_M 8

typedef float aidn_tg_v16f __attribute__((ext_vector_type(16)));
typedef _Float16 aidn_tg_v4h __attribute__((ext_vector_type(4)));
typedef short aidn_tg_v4s __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int aidn_tg_row(int i, int lane)
{
    return 8 * (i / 4) + 4 * (lane / 32) + (i % 4);
}

// FP8 E4M3 in the encoding the target's MFMA reads: FNUZ (bias 8, NaN 0x80, no -0) on gfx940-942, OCP E4M3FN (bias 7,
// NaN S.1111.111) on gfx950. Subnormals decode exactly.
__device__ __forceinline__ float aidn_tg_fp8_value(unsigned int v)
{
#ifdef AIDN_TG_FP8_FNUZ
    const int bias = 8;
    if (v == 0x80u) return __builtin_nanf("""");
#else
    const int bias = 7;
    if ((v & 0x7Fu) == 0x7Fu) return __builtin_nanf("""");
#endif
    const int e = (int)((v >> 3) & 15u);
    const int m = (int)(v & 7u);
    const float mag = e == 0 ? ldexpf((float)m, 1 - bias - 3) : ldexpf((float)(8 + m), e - bias - 3);
    return (v & 0x80u) ? -mag : mag;
}

// The scalar body non-matrix-core targets compile (never selected there): same output ownership as the MFMA layout.
template <class T>
__device__ __forceinline__ void aidn_tg_scalar_step(aidn_tg_v16f& acc, const typename T::S* a, const typename T::S* b,
    int ld, int lane, int kk)
{
    for (int i = 0; i < 16; i++) {
        const typename T::S* ar = a + aidn_tg_row(i, lane) * ld + kk;
        const typename T::S* bc = b + (lane % 32) * ld + kk;
        float s = 0.0f;
        for (int k = 0; k < T::KSTEP; k++) s += T::value(ar[k]) * T::value(bc[k]);
        acc[i] += s;
    }
}

struct aidn_tg_f32 {
    typedef float In;
    typedef float S;
    enum { BK = 16, PAD = 1, KSTEP = 2 };
    static __device__ __forceinline__ S load(const In* p, long long i) { return p[i]; }
    static __device__ __forceinline__ S zero() { return 0.0f; }
    static __device__ __forceinline__ float value(S v) { return v; }
    static __device__ __forceinline__ void step(aidn_tg_v16f& acc, const S* a, const S* b, int ld, int lane, int kk)
    {
#ifdef AIDN_TG_MFMA
        const int o = (lane % 32) * ld + kk + lane / 32;
        acc = __builtin_amdgcn_mfma_f32_32x32x2f32(a[o], b[o], acc, 0, 0, 0);
#else
        aidn_tg_scalar_step<aidn_tg_f32>(acc, a, b, ld, lane, kk);
#endif
    }
};

struct aidn_tg_f16 {
    typedef unsigned short In;
    typedef _Float16 S;
    enum { BK = 32, PAD = 4, KSTEP = 8 };
    static __device__ __forceinline__ S load(const In* p, long long i) { return __builtin_bit_cast(_Float16, p[i]); }
    static __device__ __forceinline__ S zero() { return (_Float16)0.0f; }
    static __device__ __forceinline__ float value(S v) { return (float)v; }
    static __device__ __forceinline__ void step(aidn_tg_v16f& acc, const S* a, const S* b, int ld, int lane, int kk)
    {
#ifdef AIDN_TG_MFMA
        const int o = (lane % 32) * ld + kk + 4 * (lane / 32);
        aidn_tg_v4h av, bv;
        for (int j = 0; j < 4; j++) { av[j] = a[o + j]; bv[j] = b[o + j]; }
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(av, bv, acc, 0, 0, 0);
#else
        aidn_tg_scalar_step<aidn_tg_f16>(acc, a, b, ld, lane, kk);
#endif
    }
};

struct aidn_tg_bf16 {
    typedef unsigned short In;
    typedef unsigned short S;
    enum { BK = 32, PAD = 4, KSTEP = 8 };
    static __device__ __forceinline__ S load(const In* p, long long i) { return p[i]; }
    static __device__ __forceinline__ S zero() { return (unsigned short)0; }
    static __device__ __forceinline__ float value(S v) { return __builtin_bit_cast(float, (unsigned int)v << 16); }
    static __device__ __forceinline__ void step(aidn_tg_v16f& acc, const S* a, const S* b, int ld, int lane, int kk)
    {
#ifdef AIDN_TG_MFMA_BF16
        const int o = (lane % 32) * ld + kk + 4 * (lane / 32);
        aidn_tg_v4s av, bv;
        for (int j = 0; j < 4; j++) { av[j] = (short)a[o + j]; bv[j] = (short)b[o + j]; }
        acc = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(av, bv, acc, 0, 0, 0);
#else
        aidn_tg_scalar_step<aidn_tg_bf16>(acc, a, b, ld, lane, kk);
#endif
    }
};

struct aidn_tg_fp8 {
    typedef unsigned char In;
    typedef unsigned char S;
    enum { BK = 64, PAD = 8, KSTEP = 16 };
    static __device__ __forceinline__ S load(const In* p, long long i) { return p[i]; }
    static __device__ __forceinline__ S zero() { return (unsigned char)0; }
    static __device__ __forceinline__ float value(S v) { return aidn_tg_fp8_value(v); }
    static __device__ __forceinline__ void step(aidn_tg_v16f& acc, const S* a, const S* b, int ld, int lane, int kk)
    {
#ifdef AIDN_TG_MFMA_FP8
        const int o = (lane % 32) * ld + kk + 8 * (lane / 32);
        // long long, never long: HIP on a Windows host uses LLP64 for device code too, where long is 32-bit and the
        // shifts by 32..56 below would be undefined (the offline gate's data-model pass pins this).
        long long av = 0, bv = 0;
        for (int j = 0; j < 8; j++) {
            av |= (long long)a[o + j] << (8 * j);
            bv |= (long long)b[o + j] << (8 * j);
        }
        acc = __builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8(av, bv, acc, 0, 0, 0);
#else
        aidn_tg_scalar_step<aidn_tg_fp8>(acc, a, b, ld, lane, kk);
#endif
    }
};

// MI300 / MI350 dispatch workgroup i to XCD i % numXcd. Remap so XCD x runs a contiguous range of logical tiles
// (a bijection on [0, total): XCDs below 'tall' get 'per' tiles, the rest per - 1).
__device__ __forceinline__ int aidn_tg_xcd_swizzle(int pid, int total, int numXcd)
{
    if (numXcd <= 1) return pid;
    const int per = (total + numXcd - 1) / numXcd;
    int tall = total % numXcd;
    if (tall == 0) tall = numXcd;
    const int xcd = pid % numXcd;
    const int local = pid / numXcd;
    return xcd < tall ? xcd * per + local : tall * per + (xcd - tall) * (per - 1) + local;
}

// Logical tile -> (tile row, tile column), TG_GROUP_M tile rows at a time so consecutive tiles share B columns in L2.
__device__ __forceinline__ void aidn_tg_tile(int pid, int tilesM, int tilesN, int* tm, int* tn)
{
    const int inGroup = TG_GROUP_M * tilesN;
    const int firstM = (pid / inGroup) * TG_GROUP_M;
    const int rows = tilesM - firstM < TG_GROUP_M ? tilesM - firstM : TG_GROUP_M;
    *tm = firstM + (pid % inGroup) % rows;
    *tn = (pid % inGroup) / rows;
}

template <class T, int TM, int TN>
__device__ __forceinline__ void aidn_tg_fetch(const typename T::In* __restrict__ A, const typename T::In* __restrict__ B,
    typename T::S* ra, typename T::S* rb, int M, int N, int K, int row0, int col0, int k0, int kEnd, int tid)
{
    #pragma unroll
    for (int i = 0; i < (TM * T::BK) / TG_BLOCK; i++) {
        const int idx = tid + i * TG_BLOCK;
        const int gr = row0 + idx / T::BK;
        const int gk = k0 + idx % T::BK;
        ra[i] = (gr < M && gk < kEnd) ? T::load(A, (long long)gr * K + gk) : T::zero();
    }
    #pragma unroll
    for (int i = 0; i < (TN * T::BK) / TG_BLOCK; i++) {
        const int idx = tid + i * TG_BLOCK;
        const int gk = k0 + idx / TN;
        const int gc = col0 + idx % TN;
        rb[i] = (gk < kEnd && gc < N) ? T::load(B, (long long)gk * N + gc) : T::zero();
    }
}

// A tile row-major [TM][LD] and B transposed [TN][LD] in LDS: each lane's operand run is contiguous along K.
template <class T, int TM, int TN>
__device__ __forceinline__ void aidn_tg_stage(typename T::S* as, typename T::S* bs, const typename T::S* ra,
    const typename T::S* rb, int tid)
{
    const int ld = T::BK + T::PAD;
    #pragma unroll
    for (int i = 0; i < (TM * T::BK) / TG_BLOCK; i++) {
        const int idx = tid + i * TG_BLOCK;
        as[(idx / T::BK) * ld + idx % T::BK] = ra[i];
    }
    #pragma unroll
    for (int i = 0; i < (TN * T::BK) / TG_BLOCK; i++) {
        const int idx = tid + i * TG_BLOCK;
        bs[(idx % TN) * ld + idx / TN] = rb[i];
    }
}

template <class T, int TM, int TN>
__device__ __forceinline__ void aidn_tg_gemm(const typename T::In* __restrict__ A, const typename T::In* __restrict__ B,
    float* __restrict__ C, float* __restrict__ W, int M, int N, int K, float alpha, float beta, int kChunk, int numXcd)
{
    typedef typename T::S S;
    const int LD = T::BK + T::PAD;
    const int FM = TM / 64;
    const int FN = TN / 64;
    __shared__ S As[2][TM * (T::BK + T::PAD)];
    __shared__ S Bs[2][TN * (T::BK + T::PAD)];

    const int tid = threadIdx.x;
    const int wave = tid / TG_WAVE;
    const int lane = tid % TG_WAVE;
    const int tilesM = (M + TM - 1) / TM;
    const int tilesN = (N + TN - 1) / TN;
    // The dispatcher hands out workgroups round-robin over XCDs in linear (x fastest) order over the whole grid,
    // split index included, so the swizzle runs over that linear id; tiles of one split then stay contiguous per XCD.
    const int tilesTotal = tilesM * tilesN;
    const int mapped = aidn_tg_xcd_swizzle((int)blockIdx.y * tilesTotal + (int)blockIdx.x, tilesTotal * (int)gridDim.y, numXcd);
    const int splitIdx = mapped / tilesTotal;
    int tm, tn;
    aidn_tg_tile(mapped % tilesTotal, tilesM, tilesN, &tm, &tn);
    const int row0 = tm * TM;
    const int col0 = tn * TN;
    const int waveRow = (wave / 2) * (TM / 2);
    const int waveCol = (wave % 2) * (TN / 2);
    const int kBegin = splitIdx * kChunk;
    const int kEnd = K < kBegin + kChunk ? K : kBegin + kChunk;
    const int tiles = kEnd > kBegin ? (kEnd - kBegin + T::BK - 1) / T::BK : 0;

    aidn_tg_v16f acc[FM][FN];
    #pragma unroll
    for (int fm = 0; fm < FM; fm++)
        #pragma unroll
        for (int fn = 0; fn < FN; fn++)
            #pragma unroll
            for (int i = 0; i < 16; i++) acc[fm][fn][i] = 0.0f;

    S ra[(TM * T::BK) / TG_BLOCK];
    S rb[(TN * T::BK) / TG_BLOCK];
    if (tiles > 0) {
        aidn_tg_fetch<T, TM, TN>(A, B, ra, rb, M, N, K, row0, col0, kBegin, kEnd, tid);
        aidn_tg_stage<T, TM, TN>(As[0], Bs[0], ra, rb, tid);
    }
    __syncthreads();

    for (int t = 0; t < tiles; t++) {
        const int buf = t & 1;
        // Prefetch the next K tile into registers while this one runs on the matrix cores.
        if (t + 1 < tiles) aidn_tg_fetch<T, TM, TN>(A, B, ra, rb, M, N, K, row0, col0, kBegin + (t + 1) * T::BK, kEnd, tid);
        const S* a = As[buf];
        const S* b = Bs[buf];
        #pragma unroll
        for (int kk = 0; kk < T::BK; kk += T::KSTEP)
            #pragma unroll
            for (int fm = 0; fm < FM; fm++)
                #pragma unroll
                for (int fn = 0; fn < FN; fn++)
                    T::step(acc[fm][fn], a + (waveRow + fm * 32) * LD, b + (waveCol + fn * 32) * LD, LD, lane, kk);
        // The other buffer was last read before the previous barrier, so it is free to overwrite.
        if (t + 1 < tiles) aidn_tg_stage<T, TM, TN>(As[buf ^ 1], Bs[buf ^ 1], ra, rb, tid);
        __syncthreads();
    }

    const bool split = gridDim.y > 1;
    #pragma unroll
    for (int fm = 0; fm < FM; fm++)
        #pragma unroll
        for (int fn = 0; fn < FN; fn++)
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                const int gr = row0 + waveRow + fm * 32 + aidn_tg_row(i, lane);
                const int gc = col0 + waveCol + fn * 32 + lane % 32;
                if (gr < M && gc < N) {
                    const long long o = (long long)gr * N + gc;
                    const float v = acc[fm][fn][i];
                    if (split) W[(long long)splitIdx * M * N + o] = v;
                    else C[o] = beta == 0.0f ? alpha * v : alpha * v + beta * C[o];
                }
            }
}

#define AIDN_TG_KERNEL(NAME, T, TILE) \
extern ""C"" __global__ void __launch_bounds__(TG_BLOCK) NAME(const T::In* __restrict__ A, const T::In* __restrict__ B, \
    float* __restrict__ C, float* __restrict__ W, int M, int N, int K, float alpha, float beta, int kChunk, int numXcd) \
{ \
    aidn_tg_gemm<T, TILE, TILE>(A, B, C, W, M, N, K, alpha, beta, kChunk, numXcd); \
}

AIDN_TG_KERNEL(mfma_tuned_f32_t128, aidn_tg_f32, 128)
AIDN_TG_KERNEL(mfma_tuned_f32_t64, aidn_tg_f32, 64)
AIDN_TG_KERNEL(mfma_tuned_f16_t128, aidn_tg_f16, 128)
AIDN_TG_KERNEL(mfma_tuned_f16_t64, aidn_tg_f16, 64)
AIDN_TG_KERNEL(mfma_tuned_bf16_t128, aidn_tg_bf16, 128)
AIDN_TG_KERNEL(mfma_tuned_bf16_t64, aidn_tg_bf16, 64)
AIDN_TG_KERNEL(mfma_tuned_fp8_t128, aidn_tg_fp8, 128)
AIDN_TG_KERNEL(mfma_tuned_fp8_t64, aidn_tg_fp8, 64)

// Split-K reduction in split order: C = alpha * (W[0] + W[1] + ... + W[splits-1]) + beta * C. Deterministic.
extern ""C"" __global__ void __launch_bounds__(TG_BLOCK) mfma_splitk_reduce(const float* __restrict__ W,
    float* __restrict__ C, int M, int N, int splits, float alpha, float beta)
{
    const long long total = (long long)M * N;
    for (long long o = (long long)blockIdx.x * TG_BLOCK + threadIdx.x; o < total; o += (long long)gridDim.x * TG_BLOCK) {
        float s = 0.0f;
        for (int z = 0; z < splits; z++) s += W[(long long)z * total + o];
        C[o] = beta == 0.0f ? alpha * s : alpha * s + beta * C[o];
    }
}
";
}
