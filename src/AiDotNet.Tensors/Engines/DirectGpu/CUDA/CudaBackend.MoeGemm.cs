// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

// The fused MoE layer's expert-grouped GEMMs on the autotuned grouped-GEMM cores (CudaMoeGemmKernels), in place of the
// portable kernels' fixed 64 x 64 tiles.
public sealed partial class CudaBackend
{
    private IntPtr _moeGemmModule;
    // Set once with _moeReady: the grouped-GEMM MoE kernels built.
    private bool _moeGemmBuilt;

    /// <summary>Test hook: false keeps the fused MoE GEMMs on the portable kernels.</summary>
    internal static bool MoeGroupedGemmEnabled { get; set; } = true;

    /// <summary>
    /// Whether the grouped-GEMM MoE kernels (fp32 FMA) also serve while TF32 is allowed, in place of the tensor-core
    /// variants. TF32 permits reduced-precision products; it does not require them.
    /// </summary>
    internal static bool MoeGroupedGemmUnderTf32 { get; set; }

    // The tuned tile per (GEMM, D, F): an index into CudaMoeGemmKernels.RowTiles or WeightGradTiles, timed on the first
    // call outside a stream capture (a capture uses the default until then).
    private readonly ConcurrentDictionary<(string Gemm, int D, int F), int> _moeGemmTile = new();

    private static readonly Dictionary<string, string[]> s_moeGemmNames = BuildMoeGemmNames();

    private static Dictionary<string, string[]> BuildMoeGemmNames()
    {
        var names = new Dictionary<string, string[]>(StringComparer.Ordinal);
        foreach (var gemm in CudaMoeGemmKernels.RowGemms) names[gemm] = Names(gemm, CudaMoeGemmKernels.RowTiles);
        foreach (var gemm in CudaMoeGemmKernels.WeightGradGemms) names[gemm] = Names(gemm, CudaMoeGemmKernels.WeightGradTiles);
        return names;

        static string[] Names(string gemm, CudaGroupedGemmKernels.TileShape[] tiles)
        {
            var result = new string[tiles.Length];
            for (int i = 0; i < tiles.Length; i++) result[i] = CudaMoeGemmKernels.Name(gemm, tiles[i]);
            return result;
        }
    }

    // Built with the portable MoE module (MoeKernelsReady), as its own module, so a build failure here leaves the
    // portable kernels serving every call.
    private bool TryBuildMoeGemmKernels()
    {
        try
        {
            _moeGemmModule = CompileKernelModule(_cuDevice, CudaMoeGemmKernels.GetSource(), "moe_grouped_gemm_kernels",
                CudaMoeGemmKernels.GetKernelNames(), useFastMath: false);
            bool built = _moeGemmModule != IntPtr.Zero;
            foreach (var name in CudaMoeGemmKernels.GetKernelNames()) built &= _kernelCache.ContainsKey(name);
            return built;
        }
        catch (Exception ex) when (PortableGroupedGemm.IsBuildFailure(ex))
        {
            System.Diagnostics.Trace.TraceWarning($"CUDA grouped-GEMM MoE kernels unavailable: {ex.Message}");
            return false;
        }
    }

    unsafe bool IMoeKernelBackend.TryLaunchMoeGemm(string gemm, in MoeShape s, IGpuBuffer[] buffers)
    {
        if (!MoeGroupedGemmEnabled || buffers is null || !((IMoeKernelBackend)this).MoeKernelsReady || !_moeGemmBuilt)
            return false;
        if (((IMoeKernelBackend)this).MoeTensorCoreGemm && !MoeGroupedGemmUnderTf32) return false;
        if (!s_moeGemmNames.TryGetValue(gemm, out var names) || !_kernelCache.ContainsKey(names[0])) return false;
        bool rows = Array.IndexOf(CudaMoeGemmKernels.RowGemms, gemm) >= 0;
        var tiles = rows ? CudaMoeGemmKernels.RowTiles : CudaMoeGemmKernels.WeightGradTiles;
        int m = s.NK, d = s.D, f = s.F, g = s.G, topk = s.K;
        var (first, second) = CudaMoeGemmKernels.Extents(gemm, d, f);

        using var ctx = PushContext();
        IntPtr* handles = stackalloc IntPtr[buffers.Length];
        void** args = stackalloc void*[buffers.Length + 5];
        for (int i = 0; i < buffers.Length; i++) { handles[i] = buffers[i].Handle; args[i] = &handles[i]; }
        int n0 = buffers.Length;
        args[n0] = &m; args[n0 + 1] = &d; args[n0 + 2] = &f; args[n0 + 3] = &g; args[n0 + 4] = &topk;

        int tile = MoeGemmTile(gemm, d, f, names, rows, tiles, s.NK, s.G, first, second, args);
        // A forced, cached or default tile whose grid does not fit this shape gives way to one that does; none fits
        // declines (the caller's portable path runs).
        if (tile < 0 || !Launchable(MoeGemmGrid(rows, tiles[tile], s.NK, s.G, first, second)))
        {
            tile = -1;
            for (int i = 0; i < names.Length && tile < 0; i++)
                if (_kernelCache.ContainsKey(names[i]) && Launchable(MoeGemmGrid(rows, tiles[i], s.NK, s.G, first, second))) tile = i;
        }
        if (tile < 0 || !_kernelCache.TryGetValue(names[tile], out IntPtr kernel)) return false;
        var (gx, gy, gz) = MoeGemmGrid(rows, tiles[tile], s.NK, s.G, first, second);
        LaunchKernel3D(kernel, gx, gy, gz, CudaGroupedGemmKernels.Threads, 1, 1, args);
        return true;
    }

    // Row GEMMs: one block per (row tile, column tile), ceil(M / BM) + G row-tile slots (MoE offsets end at M, so no
    // tail tile does work). Weight gradients: one block per (expert, K tile, N tile).
    private static (uint X, uint Y, uint Z) MoeGemmGrid(bool rows, CudaGroupedGemmKernels.TileShape t, int m, int g,
        int first, int second) =>
        rows
            ? ((uint)((m + t.BM - 1) / t.BM + g), (uint)((first + t.BN - 1) / t.BN), 1u)
            : ((uint)g, (uint)((first + t.BM - 1) / t.BM), (uint)((second + t.BN - 1) / t.BN));

    private unsafe int MoeGemmTile(string gemm, int d, int f, string[] names, bool rows,
        CudaGroupedGemmKernels.TileShape[] tiles, int m, int g, int first, int second, void** args)
    {
        if (GroupedGemmForcedTile is int forced) return Math.Max(0, Math.Min(names.Length - 1, forced));
        var key = (gemm, d, f);
        if (_moeGemmTile.TryGetValue(key, out int tuned)) return tuned;
        if (!GroupedGemmAutotuneEnabled || IsStreamCapturing()) return 0;
        // The closure is built only here, on the first call of a class.
        int best = TimeTileShapes(names, i => MoeGemmGrid(rows, tiles[i], m, g, first, second), args, out bool completed);
        // A class whose timing did not complete is timed again on its next call.
        if (completed) _moeGemmTile[key] = best;
        return best;
    }
}
