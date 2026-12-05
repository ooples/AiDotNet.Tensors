// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Collections.Generic;
using System.Text;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

/// <summary>
/// The fused MoE layer's six expert-grouped GEMMs (<see cref="MoeKernelTemplate"/>: up, down, activation gradient,
/// input gradient, and the two weight gradients) on the autotuned grouped-GEMM cores of
/// <see cref="CudaGroupedGemmKernels"/>: per-group row tiles, register-prefetched double buffering, IEEE fp32 FMAs.
/// </summary>
/// <remarks>
/// <para>Each GEMM is an operand policy over the same core. The routing gather (a token's row from
/// <c>perm[r] / TOPK</c>), the SwiGLU activation (computed as A loads), the routing gates and the SwiGLU backward (in
/// the store) are fused exactly as in the portable kernels, whose expressions they repeat, so nothing intermediate is
/// written. Buffers hold integers as float values (perm, ends), as the portable kernels do.</para>
/// <para>Every tile shape accumulates in the same order (k ascending, or rows ascending), so the autotuned choice
/// never changes a result bit.</para>
/// </remarks>
internal static class CudaMoeGemmKernels
{
    /// <summary>The GEMMs, by the portable kernel each replaces.</summary>
    internal static readonly string[] RowGemms = { MoeKernelTemplate.Up, MoeKernelTemplate.Down, MoeKernelTemplate.DAct, MoeKernelTemplate.DX };

    internal static readonly string[] WeightGradGemms = { MoeKernelTemplate.WUp, MoeKernelTemplate.WDown };

    /// <summary>Row-GEMM tile shapes; index 0 is the default used before a shape is tuned.</summary>
    internal static readonly CudaGroupedGemmKernels.TileShape[] RowTiles =
    {
        new(64, 64, 4, 4), new(128, 64, 8, 4), new(64, 128, 4, 8), new(64, 32, 4, 2), new(32, 64, 2, 4),
        new(64, 64, 4, 4, 32),
    };

    /// <summary>Weight-gradient tile shapes (K x N of w[g]); index 0 is the default.</summary>
    internal static readonly CudaGroupedGemmKernels.TileShape[] WeightGradTiles =
    {
        new(64, 64, 4, 4), new(64, 32, 4, 2), new(32, 64, 2, 4), new(32, 32, 2, 2), new(64, 64, 4, 4, 32),
    };

    internal static string Name(string gemm, CudaGroupedGemmKernels.TileShape s) => $"{gemm}_gg_{s.BM}x{s.BN}x{s.KC}";

    public static string[] GetKernelNames()
    {
        var names = new List<string>();
        foreach (var gemm in RowGemms)
            foreach (var s in RowTiles) names.Add(Name(gemm, s));
        foreach (var gemm in WeightGradGemms)
            foreach (var s in WeightGradTiles) names.Add(Name(gemm, s));
        return names.ToArray();
    }

    // Each kernel's buffers, in the portable kernel's binding order (MoeKernelTemplate.Operands and the weight-gradient
    // specs), then the ints M (rows, N * TOPK), D, F, G, TOPK.
    private static readonly Dictionary<string, (string Buffers, string Policy, bool Rows)> s_kernels = new()
    {
        [MoeKernelTemplate.Up] = ("xin, perm, w1, w3, ends, h13", "MoeUpRows p{xin, perm, w1, w3, h13, D, F, TOPK, 0}", true),
        [MoeKernelTemplate.Down] = ("h13, w2, ends, o", "MoeDownRows p{h13, w2, o, D, F, 0}", true),
        [MoeKernelTemplate.DAct] = ("dy, perm, gates, w2, ends, h13, dh13", "MoeDActRows p{dy, perm, gates, w2, h13, dh13, D, F, TOPK, 1}", true),
        [MoeKernelTemplate.DX] = ("dh13, w1, w3, ends, dxs", "MoeDxRows p{dh13, w1, w3, dxs, D, F, 1}", true),
        [MoeKernelTemplate.WUp] = ("xin, perm, dh13, ends, dw1, dw3", "MoeWUp p{xin, perm, dh13, dw1, dw3, D, F, TOPK}", false),
        [MoeKernelTemplate.WDown] = ("h13, perm, gates, dy, ends, dw2", "MoeWDown p{h13, perm, gates, dy, dw2, D, F, TOPK}", false),
    };

    // The output extents (N, K) of each GEMM: rows y[M, N] = A[M, K] B; weight gradients w[G, K, N].
    private static readonly Dictionary<string, string> s_extents = new()
    {
        [MoeKernelTemplate.Up] = "2 * F, D",
        [MoeKernelTemplate.Down] = "D, F",
        [MoeKernelTemplate.DAct] = "F, D",
        [MoeKernelTemplate.DX] = "D, 2 * F",
        [MoeKernelTemplate.WUp] = "D, 2 * F",
        [MoeKernelTemplate.WDown] = "F, D",
    };

    private static readonly HashSet<string> s_written = new() { "h13", "o", "dh13", "dxs", "dw1", "dw3", "dw2" };

    /// <summary>The output extents of <paramref name="gemm"/> for a layer: (N, K) of a row GEMM, (K, N) of a weight gradient.</summary>
    internal static (int First, int Second) Extents(string gemm, int d, int f) => gemm switch
    {
        MoeKernelTemplate.Up => (2 * f, d),
        MoeKernelTemplate.Down => (d, f),
        MoeKernelTemplate.DAct => (f, d),
        MoeKernelTemplate.DX => (d, 2 * f),
        MoeKernelTemplate.WUp => (d, 2 * f),
        MoeKernelTemplate.WDown => (f, d),
        _ => throw new System.ArgumentException($"'{gemm}' is not a fused MoE GEMM.", nameof(gemm)),
    };

    public static string GetSource()
    {
        var sb = new StringBuilder(CudaGroupedGemmKernels.Body);
        sb.Append(Policies);
        foreach (var gemm in RowGemms) Append(sb, gemm, RowTiles);
        foreach (var gemm in WeightGradGemms) Append(sb, gemm, WeightGradTiles);
        return sb.ToString();
    }

    private static void Append(StringBuilder sb, string gemm, CudaGroupedGemmKernels.TileShape[] tiles)
    {
        var (buffers, policy, rows) = s_kernels[gemm];
        var parameters = new List<string>();
        foreach (var raw in buffers.Split(','))
        {
            string b = raw.Trim();
            parameters.Add(s_written.Contains(b) ? $"float* __restrict__ {b}" : $"const float* __restrict__ {b}");
        }
        string extents = s_extents[gemm];
        foreach (var s in tiles)
        {
            string core = rows ? "gg_rows_core" : "gg_wgrad_core";
            sb.Append($@"
extern ""C"" __global__ __launch_bounds__(256)
void {Name(gemm, s)}({string.Join(", ", parameters)}, int M, int D, int F, int G, int TOPK)
{{
    {policy};
    {core}<{s.BM}, {s.BN}, {s.TM}, {s.TN}, {s.KC}>(p, (const int*)ends, 1, M, {extents}, G);
}}
");
        }
    }

    // The operand policies. Index arithmetic and the SwiGLU expressions repeat the portable kernels'
    // (MoeKernelTemplate.Operands, Act, and the weight-gradient specs).
    private const string Policies = @"

__device__ __forceinline__ float moe_swiglu(float h, float u) { return (h / (1.0f + expf(-h))) * u; }

// Up: h13[r, :] = x[token(r), :] [w1 | w3][g]   (N = 2F, K = D)
struct MoeUpRows
{
    typedef long Row;
    const float* __restrict__ x; const float* __restrict__ perm; const float* __restrict__ w1; const float* __restrict__ w3;
    float* __restrict__ h13;
    int D, F, TOPK, transB;
    __device__ __forceinline__ Row row(int r) const { return (long)((int)(perm[r]) / TOPK) * D; }
    __device__ __forceinline__ float a(Row s, int k) const { return x[s + k]; }
    __device__ __forceinline__ float b(int g, int k, int n) const
    { return n < F ? w1[((long)g * D + k) * F + n] : w3[((long)g * D + k) * F + n - F]; }
    __device__ __forceinline__ void store(int g, int r, int n, float v) const { h13[(long)r * (2 * F) + n] = v; }
    __device__ __forceinline__ void zero(int r, int n) const { h13[(long)r * (2 * F) + n] = 0.0f; }
};

// Down: o[r, :] = SwiGLU(h13[r, :]) w2[g]   (N = D, K = F)
struct MoeDownRows
{
    typedef long Row;
    const float* __restrict__ h13; const float* __restrict__ w2; float* __restrict__ o;
    int D, F, transB;
    __device__ __forceinline__ Row row(int r) const { return (long)r * (2 * F); }
    __device__ __forceinline__ float a(Row s, int k) const { return moe_swiglu(h13[s + k], h13[s + F + k]); }
    __device__ __forceinline__ float b(int g, int k, int n) const { return w2[((long)g * F + k) * D + n]; }
    __device__ __forceinline__ void store(int g, int r, int n, float v) const { o[(long)r * D + n] = v; }
    __device__ __forceinline__ void zero(int r, int n) const { o[(long)r * D + n] = 0.0f; }
};

// Activation gradient: dAct[r, :] = gate(r) dy[token(r), :] w2[g]^T, then the SwiGLU backward into dh13
// (N = F, K = D)
struct MoeDActRow { long src; float gate; };
struct MoeDActRows
{
    typedef MoeDActRow Row;
    const float* __restrict__ dy; const float* __restrict__ perm; const float* __restrict__ gates;
    const float* __restrict__ w2; const float* __restrict__ h13; float* __restrict__ dh13;
    int D, F, TOPK, transB;
    __device__ __forceinline__ Row row(int r) const
    {
        int pr = (int)(perm[r]);
        Row s; s.src = (long)(pr / TOPK) * D; s.gate = gates[pr];
        return s;
    }
    __device__ __forceinline__ float a(Row s, int k) const { return s.gate * dy[s.src + k]; }
    __device__ __forceinline__ float b(int g, int k, int n) const { return w2[((long)g * F + n) * D + k]; }
    __device__ __forceinline__ void store(int g, int r, int n, float v) const
    {
        long o = (long)r * (2 * F);
        float h = h13[o + n]; float u = h13[o + F + n]; float sg = 1.0f / (1.0f + expf(-h));
        dh13[o + n] = v * u * sg * (1.0f + h * (1.0f - sg));
        dh13[o + F + n] = v * h * sg;
    }
    __device__ __forceinline__ void zero(int r, int n) const
    {
        long o = (long)r * (2 * F);
        dh13[o + n] = 0.0f;
        dh13[o + F + n] = 0.0f;
    }
};

// Input gradient: dxs[r, :] = dh13[r, :] [w1 | w3][g]^T   (N = D, K = 2F)
struct MoeDxRows
{
    typedef long Row;
    const float* __restrict__ dh13; const float* __restrict__ w1; const float* __restrict__ w3; float* __restrict__ dxs;
    int D, F, transB;
    __device__ __forceinline__ Row row(int r) const { return (long)r * (2 * F); }
    __device__ __forceinline__ float a(Row s, int k) const { return dh13[s + k]; }
    __device__ __forceinline__ float b(int g, int k, int n) const
    { return k < F ? w1[((long)g * D + n) * F + k] : w3[((long)g * D + n) * F + k - F]; }
    __device__ __forceinline__ void store(int g, int r, int n, float v) const { dxs[(long)r * D + n] = v; }
    __device__ __forceinline__ void zero(int r, int n) const { dxs[(long)r * D + n] = 0.0f; }
};

// Up weight gradient: [dw1 | dw3][g] = x[token(r), :]^T dh13[r, :] over g's rows   (K = D, N = 2F)
struct MoeWUp
{
    const float* __restrict__ x; const float* __restrict__ perm; const float* __restrict__ dh13;
    float* __restrict__ dw1; float* __restrict__ dw3;
    int D, F, TOPK;
    __device__ __forceinline__ float a(int r, int k) const { return x[(long)((int)(perm[r]) / TOPK) * D + k]; }
    __device__ __forceinline__ float c(int r, int n) const { return dh13[(long)r * (2 * F) + n]; }
    __device__ __forceinline__ void store(int g, int k, int n, float v) const
    {
        if (n < F) dw1[((long)g * D + k) * F + n] = v;
        else dw3[((long)g * D + k) * F + n - F] = v;
    }
};

// Down weight gradient: dw2[g] = SwiGLU(h13[r, :])^T (gate(r) dy[token(r), :]) over g's rows   (K = F, N = D)
struct MoeWDown
{
    const float* __restrict__ h13; const float* __restrict__ perm; const float* __restrict__ gates;
    const float* __restrict__ dy; float* __restrict__ dw2;
    int D, F, TOPK;
    __device__ __forceinline__ float a(int r, int k) const
    { return moe_swiglu(h13[(long)r * (2 * F) + k], h13[(long)r * (2 * F) + F + k]); }
    __device__ __forceinline__ float c(int r, int n) const
    {
        int pr = (int)(perm[r]);
        return gates[pr] * dy[(long)(pr / TOPK) * D + n];
    }
    __device__ __forceinline__ void store(int g, int k, int n, float v) const { dw2[((long)g * F + k) * D + n] = v; }
};
";
}
