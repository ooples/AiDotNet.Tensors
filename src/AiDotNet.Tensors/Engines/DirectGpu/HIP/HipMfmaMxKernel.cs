// Copyright (c) CrowdTrainer LLC. All rights reserved.
// MX-scaled MFMA GEMM for gfx950 (MI350X / MI355X): v_mfma_scale_f32_32x32x64_f8f6f4 (#1747 step C).
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

/// <summary>
/// An OCP Microscaling (MX) element format; the value is the format code the gfx950 scaled MFMA takes
/// (cbsz / blgp): 0 FP8 E4M3, 1 BF8 E5M2, 2 FP6 E2M3, 3 BF6 E3M2, 4 FP4 E2M1.
/// </summary>
internal enum MxElementFormat
{
    /// <summary>MXFP8 E4M3 (OCP E4M3FN: bias 7, NaN S.1111.111, no infinity).</summary>
    E4M3 = 0,

    /// <summary>MXFP8 E5M2 (bias 15, IEEE-style infinity and NaN).</summary>
    E5M2 = 1,

    /// <summary>MXFP6 E2M3 (bias 1, no infinity or NaN).</summary>
    E2M3 = 2,

    /// <summary>MXFP6 E3M2 (bias 3, no infinity or NaN).</summary>
    E3M2 = 3,

    /// <summary>MXFP4 E2M1 (bias 1, no infinity or NaN).</summary>
    E2M1 = 4,
}

/// <summary>
/// The MX GEMM: <c>C = alpha * (A x B^T) + beta * C</c> with A [M x K] and Bt [N x K] MX operands, one E8M0 scale per
/// 32 consecutive K elements of each row (<see cref="ScalingRecipe.BlockWise1x32"/>, unswizzled):
/// scaleA [M x K/32], scaleB [N x K/32].
/// </summary>
/// <remarks>
/// <para>Storage: each row packs its K elements little-endian into 32-bit words, element j at bits
/// <c>[j * bits, (j + 1) * bits)</c> of the row's bit stream (a 32-element block is <c>bits</c> words: 8 for FP8, 6 for
/// FP6, 4 for FP4); K must be a multiple of 32. <see cref="HipMatrixCoreNumerics.PackMx"/> builds this layout.</para>
/// <para>Register layout: for lane l of 64, the A operand is the 32-element block
/// <c>A[l % 32][32 * (l / 32) .. +32)</c> of the 64-deep K step, packed as stored, with its block scale in byte 0 of
/// the lane's scale register (opsel 0); B likewise over Bt; the accumulator is the 32 x 32 layout of
/// <see cref="HipMfmaKernel"/>. Sources, and how far each confirms it:</para>
/// <list type="bullet">
/// <item>K split and scale: ROCm/aiter PR #3222 (FlyDSL sage MXFP4, probes
/// op_tests/flydsl_tests/probes/probe_mfma_32x32x64_fp4_{layout,opselhi,perlane_scale}.py, run on gfx950): "klane=0 ->
/// K[0:32], klane=1 -> K[32:64]", "the scale operand is a per-lane VGPR", "opselA selects exactly one of four e8m0
/// bytes ... applied to all K=64 in the call". That the K half is lane / 32 (rows/columns by lane % 32) is our reading
/// of "klane", consistent with every 32 x 32 MFMA's documented layout; the PR does not spell it out.</item>
/// <item>The scale-operand semantics (opsel byte of a 32-bit E8M0 register, per operand): LLVM's definition of
/// <c>llvm.amdgcn.mfma.scale.f32.32x32x64.f8f6f4</c> (PR #116723 and AMDGPUUsage).</item>
/// <item>FP4 element order within a byte, element 0 in the low nibble: composable_kernel ck_tile pk_fp4.hpp
/// (<c>pack(x0, x1) = (x1 &lt;&lt; 4) | (x0 &amp; 0xF)</c>), which feeds this instruction.</item>
/// <item>FP8 (one byte per element, in K order) follows the non-scaled FP8 MFMAs.</item>
/// <item>NOT confirmed by any primary source we found: the FP6 (E2M3 / E3M2) bit order across the six operand
/// registers. We assume the same little-endian bit stream as FP4 / FP8 (element j at bits [6j, 6j + 6)). Until an
/// MI350 run or AMD's CDNA4 ISA section 7 tables confirm it, the FP6 kernels rest on that assumption; the backend's one-time
/// self-test against the CPU reference disables any format whose layout is wrong on the device.</item>
/// </list>
/// <para>Validated by clang (gfx950 emits the instruction) and lane-level emulation of that layout against
/// <see cref="HipMatrixCoreNumerics.ReferenceMxGemm"/>; not run on MI350 hardware.</para>
/// </remarks>
internal static class HipMfmaMxKernel
{
    internal const string ModuleName = "mfma_mx";
    internal const int Tile = 64;
    internal const int BlockSize = 256;

    internal static string KernelName(MxElementFormat format) => format switch
    {
        MxElementFormat.E4M3 => "mfma_mx_e4m3",
        MxElementFormat.E5M2 => "mfma_mx_e5m2",
        MxElementFormat.E2M3 => "mfma_mx_e2m3",
        MxElementFormat.E3M2 => "mfma_mx_e3m2",
        MxElementFormat.E2M1 => "mfma_mx_e2m1",
        _ => throw new ArgumentOutOfRangeException(nameof(format)),
    };

    internal static string[] GetKernelNames() => new[]
    {
        KernelName(MxElementFormat.E4M3), KernelName(MxElementFormat.E5M2), KernelName(MxElementFormat.E2M3),
        KernelName(MxElementFormat.E3M2), KernelName(MxElementFormat.E2M1),
    };

    /// <summary>Only gfx950 has the scaled MFMA.</summary>
    internal static bool Supports(AmdGpuArchitecture architecture) => architecture == AmdGpuArchitecture.MI350;

    internal static string GetSource() => @"
// ===========================================================================
// MX-scaled MFMA GEMM (gfx950): C = alpha * A * Bt^T + beta * C, MX operands with E8M0 scales per 32 K elements.
// v_mfma_scale_f32_32x32x64_f8f6f4, lane l of 64: A operand = the 32-element block A[l % 32][kb*32 + 32*(l/32) ..),
// packed as stored (bits words), scale byte 0 of the scale register = that block's E8M0 scale; B likewise over Bt.
// Accumulator item i: D[8 * (i / 4) + 4 * (l / 32) + (i % 4)][l % 32].
// ===========================================================================

#if defined(__gfx950__)
#define AIDN_MX_MFMA 1
#endif

#define MX_BLOCK 256
#define MX_WAVE 64
#define MX_TILE 64

typedef float aidn_mx_v16f __attribute__((ext_vector_type(16)));
typedef int aidn_mx_v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int aidn_mx_row(int i, int lane)
{
    return 8 * (i / 4) + 4 * (lane / 32) + (i % 4);
}

// Element j of a packed block (BITS-bit fields, little-endian across 32-bit words).
template <int BITS>
__device__ __forceinline__ unsigned int aidn_mx_field(const unsigned int* words, int j)
{
    const int bit = j * BITS;
    const int w = bit >> 5;
    const int sh = bit & 31;
    unsigned int v = words[w] >> sh;
    if (sh + BITS > 32) v |= words[w + 1] << (32 - sh);
    return v & ((1u << BITS) - 1u);
}

// OCP MX element decode: E4M3 (FN), E5M2, E2M3, E3M2, E2M1; subnormals exact.
template <int FMT>
__device__ __forceinline__ float aidn_mx_decode(unsigned int v)
{
    const int EB = FMT == 0 ? 4 : FMT == 1 ? 5 : FMT == 2 ? 2 : FMT == 3 ? 3 : 2;
    const int MB = FMT == 0 ? 3 : FMT == 1 ? 2 : FMT == 2 ? 3 : FMT == 3 ? 2 : 1;
    const int BIAS = FMT == 0 ? 7 : FMT == 1 ? 15 : FMT == 2 ? 1 : FMT == 3 ? 3 : 1;
    const unsigned int mag = v & ((1u << (EB + MB)) - 1u);
    const bool neg = ((v >> (EB + MB)) & 1u) != 0u;
    const int e = (int)(mag >> MB);
    const int m = (int)(mag & ((1u << MB) - 1u));
    if (FMT == 0 && mag == 0x7Fu) return __builtin_nanf("""");
    if (FMT == 1 && e == 31) return m == 0 ? (neg ? -__builtin_inff() : __builtin_inff()) : __builtin_nanf("""");
    const float x = e == 0 ? ldexpf((float)m, 1 - BIAS - MB) : ldexpf((float)((1 << MB) + m), e - BIAS - MB);
    return neg ? -x : x;
}

__device__ __forceinline__ float aidn_mx_scale(unsigned int s)
{
    return s == 255u ? __builtin_nanf("""") : ldexpf(1.0f, (int)s - 127);
}

template <int FMT, int BITS>
__device__ __forceinline__ void aidn_mx_gemm(const unsigned int* __restrict__ A, const unsigned char* __restrict__ SA,
    const unsigned int* __restrict__ B, const unsigned char* __restrict__ SB, float* __restrict__ C,
    int M, int N, int K, float alpha, float beta)
{
    const int wave = threadIdx.x / MX_WAVE;
    const int lane = threadIdx.x % MX_WAVE;
    const int rowBase = blockIdx.x * MX_TILE + (wave / 2) * 32;
    const int colBase = blockIdx.y * MX_TILE + (wave % 2) * 32;
    const int kBlocks = K / 32;
    const long long rowWords = (long long)kBlocks * BITS;

    aidn_mx_v16f acc;
    #pragma unroll
    for (int i = 0; i < 16; i++) acc[i] = 0.0f;

#ifdef AIDN_MX_MFMA
    const int r = rowBase + lane % 32;
    const int c = colBase + lane % 32;
    for (int kb = 0; kb < kBlocks; kb += 2) {
        const int blk = kb + lane / 32;
        aidn_mx_v8i a, b;
        #pragma unroll
        for (int w = 0; w < 8; w++) { a[w] = 0; b[w] = 0; }
        int sa = 127, sb = 127;
        if (r < M && blk < kBlocks) {
            #pragma unroll
            for (int w = 0; w < BITS; w++) a[w] = (int)A[r * rowWords + (long long)blk * BITS + w];
            sa = SA[(long long)r * kBlocks + blk];
        }
        if (c < N && blk < kBlocks) {
            #pragma unroll
            for (int w = 0; w < BITS; w++) b[w] = (int)B[c * rowWords + (long long)blk * BITS + w];
            sb = SB[(long long)c * kBlocks + blk];
        }
        acc = __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(a, b, acc, FMT, FMT, 0, sa, 0, sb);
    }
#else
    // Scalar body for targets without the scaled MFMA (never selected there); same output ownership.
    for (int i = 0; i < 16; i++) {
        const int r = rowBase + aidn_mx_row(i, lane);
        const int c = colBase + lane % 32;
        if (r >= M || c >= N) continue;
        float s = 0.0f;
        for (int blk = 0; blk < kBlocks; blk++) {
            const unsigned int* aw = A + r * rowWords + (long long)blk * BITS;
            const unsigned int* bw = B + c * rowWords + (long long)blk * BITS;
            const float scale = aidn_mx_scale(SA[(long long)r * kBlocks + blk]) * aidn_mx_scale(SB[(long long)c * kBlocks + blk]);
            float part = 0.0f;
            for (int j = 0; j < 32; j++)
                part += aidn_mx_decode<FMT>(aidn_mx_field<BITS>(aw, j)) * aidn_mx_decode<FMT>(aidn_mx_field<BITS>(bw, j));
            s += part * scale;
        }
        acc[i] = s;
    }
#endif

    #pragma unroll
    for (int i = 0; i < 16; i++) {
        const int gr = rowBase + aidn_mx_row(i, lane);
        const int gc = colBase + lane % 32;
        if (gr < M && gc < N) {
            const long long o = (long long)gr * N + gc;
            C[o] = beta == 0.0f ? alpha * acc[i] : alpha * acc[i] + beta * C[o];
        }
    }
}

#define AIDN_MX_KERNEL(NAME, FMT, BITS) \
extern ""C"" __global__ void __launch_bounds__(MX_BLOCK) NAME(const unsigned int* __restrict__ A, \
    const unsigned char* __restrict__ SA, const unsigned int* __restrict__ B, const unsigned char* __restrict__ SB, \
    float* __restrict__ C, int M, int N, int K, float alpha, float beta) \
{ \
    aidn_mx_gemm<FMT, BITS>(A, SA, B, SB, C, M, N, K, alpha, beta); \
}

AIDN_MX_KERNEL(mfma_mx_e4m3, 0, 8)
AIDN_MX_KERNEL(mfma_mx_e5m2, 1, 8)
AIDN_MX_KERNEL(mfma_mx_e2m3, 2, 6)
AIDN_MX_KERNEL(mfma_mx_e3m2, 3, 6)
AIDN_MX_KERNEL(mfma_mx_e2m1, 4, 4)
";
}
