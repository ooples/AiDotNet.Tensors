// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// The capability every DirectGpu backend implements for <see cref="MoeKernelTemplate"/>: whether its module built, and
/// one launch of a kernel over <c>groups</c> 256-thread groups with the kernel's buffers (binding order) and ints.
/// </summary>
internal interface IMoeKernelBackend
{
    bool MoeKernelsReady { get; }

    /// <summary>
    /// Whether the expert-grouped GEMMs launch their tensor-core variants (<see cref="MoeKernelTemplate.TensorCoreKernels"/>,
    /// named with <see cref="MoeKernelTemplate.TensorCoreSuffix"/>) now: the backend built them and the precision policy
    /// allows them. Read at each launch.
    /// </summary>
    bool MoeTensorCoreGemm { get; }

    /// <summary>
    /// Whether the backend has the cp.async-staged bf16-weight forward GEMMs (<see cref="MoeKernelTemplate.AsyncStagedSuffix"/>,
    /// CUDA only) to run while <see cref="MoeTensorCoreGemm"/>; the other backends' matrix-core GEMMs have no such variant.
    /// </summary>
    bool MoeAsyncStagedGemm { get; }

    /// <summary>
    /// Whether the forward's grouped GEMMs can read bf16 expert weights (<see cref="MoeKernelTemplate.Bf16WeightSuffix"/>):
    /// two values per 32-bit word, widened as they load.
    /// </summary>
    bool MoeBf16WeightGemm { get; }

    void LaunchMoeKernel(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints);

    /// <summary>
    /// Runs the expert-grouped GEMM <paramref name="gemm"/> (<see cref="MoeKernelTemplate.Up"/>, <c>Down</c>, <c>DAct</c>,
    /// <c>DX</c>, <c>WUp</c> or <c>WDown</c>) over <paramref name="buffers"/> (the portable kernel's buffers, in its
    /// binding order) with a backend-specific kernel that computes the same fp32 result, and returns true; or returns
    /// false, launching nothing, so the portable kernel runs. Only CUDA has such kernels (autotuned grouped-GEMM tiles).
    /// </summary>
    bool TryLaunchMoeGemm(string gemm, in MoeShape s, IGpuBuffer[] buffers);
}

/// <summary>Shapes of one fused MoE call: N tokens of width D, G experts, top-K, expert hidden width F, B sequences.</summary>
internal readonly struct MoeShape
{
    internal MoeShape(int n, int d, int g, int k, int f, int b)
    {
        N = n; D = d; G = g; K = k; F = f; B = b;
    }

    internal int N { get; }
    internal int D { get; }
    internal int G { get; }
    internal int K { get; }
    internal int F { get; }
    internal int B { get; }
    internal int NK => N * K;

    /// <summary>The kernels' limits: top-k in registers, float-exact indices, sequences that split the tokens evenly.</summary>
    internal bool Admitted =>
        N > 0 && D > 0 && G > 0 && F > 0 && K > 0 && K <= MoeKernelTemplate.MaxTopK && K <= G && B > 0 && N % B == 0
        && (long)N * K < (1 << 24) && (long)N * K * Math.Max(2L * F, D) <= int.MaxValue && (long)N * G <= int.MaxValue
        && (long)G * D * F <= int.MaxValue;
}

/// <summary>
/// The launch sequence of the fused MoE layer over device buffers, shared by every backend (see
/// <see cref="MoeKernelTemplate"/> for what each kernel computes). Nothing here reads device memory on the host.
/// </summary>
internal static class PortableMoe
{
    private const int MaxGroupsPerLaunch = 65535;
    private const int MaxElementsPerLaunch = MaxGroupsPerLaunch * MoeKernelTemplate.GroupSize;
    internal const int MaxSortSlotsPerSlice = 65536;
    private const int T = MoeKernelTemplate.Tile;

    /// <summary>Tests: the up and down GEMM kernels each <see cref="Forward"/> on this thread launches, each reported once
    /// all its launches were submitted (an engine-level test cannot otherwise tell a bf16-weight or cp.async-staged launch
    /// from a fallback that computes the same values). A launch the backend rejects is not reported.</summary>
    [ThreadStatic] internal static Action<string>? ForwardGemmObserver;

    private static int Tiles(int extent) => (extent + T - 1) / T;

    /// <summary>The suffix <see cref="ForwardGemmObserver"/> reports for a GEMM the backend ran with its own kernel
    /// (<see cref="IMoeKernelBackend.TryLaunchMoeGemm"/>).</summary>
    internal const string BackendGemmSuffix = "_gg";

    private static int Groups(long threads) => (int)((threads + MoeKernelTemplate.GroupSize - 1) / MoeKernelTemplate.GroupSize);

    private static void Tiled(IMoeKernelBackend be, string kernel, long total, IGpuBuffer[] buffers, int[] ints)
    {
        // tileBase is ints[5] in both GEMM int lists.
        for (long first = 0; first < total; first += MaxGroupsPerLaunch)
        {
            var slice = (int[])ints.Clone();
            slice[5] = (int)first;
            be.LaunchMoeKernel(kernel, (int)Math.Min(MaxGroupsPerLaunch, total - first), buffers, slice);
        }
    }

    private static void Elementwise(IMoeKernelBackend be, string kernel, int total, IGpuBuffer[] buffers, int[] ints)
    {
        // baseOffset is the last int of Route and Combine (DScores chunks by workgroup: ChunkedGroups).
        int baseSlot = ints.Length - 1;
        for (long baseOffset = 0; baseOffset < total; baseOffset += MaxElementsPerLaunch)
        {
            int chunk = (int)Math.Min(MaxElementsPerLaunch, total - baseOffset);
            var slice = (int[])ints.Clone();
            slice[baseSlot] = (int)baseOffset;
            be.LaunchMoeKernel(kernel, Groups(chunk), buffers, slice);
        }
    }

    private static void ChunkedGroups(IMoeKernelBackend be, string kernel, int totalGroups, IGpuBuffer[] buffers, int[] ints)
    {
        int baseSlot = ints.Length - 1;
        for (long first = 0; first < totalGroups; first += MaxGroupsPerLaunch)
        {
            int count = (int)Math.Min(MaxGroupsPerLaunch, totalGroups - first);
            var slice = (int[])ints.Clone();
            slice[baseSlot] = (int)first;
            be.LaunchMoeKernel(kernel, count, buffers, slice);
        }
    }

    internal static void LaunchSort(IMoeKernelBackend be, in MoeShape s, IGpuBuffer ids, IGpuBuffer perm,
        IGpuBuffer pos, IGpuBuffer ends, IGpuBuffer loads)
    {
        int sps = s.NK / s.B;
        var buffers = new[] { ids, perm, pos, ends, loads };
        if (s.NK <= MaxSortSlotsPerSlice)
        {
            ChunkedGroups(be, MoeKernelTemplate.Sort, s.G, buffers,
                new[] { s.NK, s.G, s.B, sps, 0, s.NK, 3, 0 });
            return;
        }

        int sliceSlots = sps <= MaxSortSlotsPerSlice
            ? (MaxSortSlotsPerSlice / sps) * sps
            : MaxSortSlotsPerSlice;

        for (long slotStart = 0; slotStart < s.NK; slotStart += sliceSlots)
        {
            int slotEnd = (int)Math.Min(s.NK, slotStart + sliceSlots);
            int phase = slotStart == 0 ? 0 : 1;
            ChunkedGroups(be, MoeKernelTemplate.Sort, s.G, buffers,
                new[] { s.NK, s.G, s.B, sps, (int)slotStart, slotEnd, phase, 0 });
        }

        for (long slotStart = 0; slotStart < s.NK; slotStart += sliceSlots)
        {
            int slotEnd = (int)Math.Min(s.NK, slotStart + sliceSlots);
            ChunkedGroups(be, MoeKernelTemplate.Sort, s.G, buffers,
                new[] { s.NK, s.G, s.B, sps, (int)slotStart, slotEnd, 2, 0 });
        }
    }

    // A grouped GEMM kernel's name: its tensor-core variant when the backend runs them.
    private static string GemmKernel(IMoeKernelBackend be, string name, bool bf16Weights = false) =>
        name + (be.MoeTensorCoreGemm ? MoeKernelTemplate.TensorCoreSuffix : "") + (bf16Weights ? MoeKernelTemplate.Bf16WeightSuffix : "");

    // The forward GEMMs' kernels: the cp.async-staged tensor-core pair, which passes the SwiGLU activation from the up- to
    // the down-projection (MoeKernelTemplate.SwiGluActSuffix; bit-identical), when bf16 weights run on the tensor cores,
    // MoeKernelTemplate.AsyncStagingApplies to both, and every operand they copy 16 bytes at a time starts on a 16-byte
    // boundary (the shape check covers only the offsets within each buffer); otherwise the register-staged pair. The
    // pair is chosen together: the staged down-projection reads the activation only the staged up-projection writes.
    private static (string Up, string Down) ForwardGemmKernels(IMoeKernelBackend be, bool bf16Weights, in MoeShape s,
        IGpuBuffer x, IGpuBuffer w1, IGpuBuffer w3, IGpuBuffer h13, IGpuBuffer w2)
    {
        bool staged = bf16Weights && be.MoeTensorCoreGemm && be.MoeAsyncStagedGemm
            && MoeKernelTemplate.AsyncStagingApplies(true, 2 * s.F, s.D, s.F)
            && MoeKernelTemplate.AsyncStagingApplies(false, s.D, s.F, s.F)
            && AsyncAligned(new[] { x, w1, w3, h13, w2 });
        const string suffix = MoeKernelTemplate.AsyncStagedSuffix + MoeKernelTemplate.SwiGluActSuffix + MoeKernelTemplate.Bf16WeightSuffix;
        return staged
            ? (MoeKernelTemplate.Up + suffix, MoeKernelTemplate.Down + suffix)
            : (GemmKernel(be, MoeKernelTemplate.Up, bf16Weights), GemmKernel(be, MoeKernelTemplate.Down, bf16Weights));
    }

    // The async-staged kernels exist only on CUDA, where a buffer's handle is its device address; a view of a buffer
    // (CudaBufferView, e.g. a contiguous input at a storage offset) starts at the parent's address plus its byte offset,
    // which need not be a multiple of 16.
    private static bool AsyncAligned(IGpuBuffer[] buffers)
    {
        foreach (var b in buffers)
            if ((b.Handle.ToInt64() & 15) != 0) return false;
        return true;
    }

    private static int[] Gemm(int m, int n, int kd, in MoeShape s) =>
        new[] { m, n, kd, s.G, Tiles(n), 0, s.K, s.F };

    private static int[] Wgrad(int p, int nn, in MoeShape s) =>
        new[] { p, nn, s.G, Tiles(p), Tiles(nn), 0, s.K, s.F };

    internal static void LaunchRoute(IMoeKernelBackend be, int n, int g, int k, IGpuBuffer scores, IGpuBuffer? bias,
        IGpuBuffer ids, IGpuBuffer gates, IGpuBuffer ssum) =>
        Elementwise(be, MoeKernelTemplate.Route, n, new[] { scores, bias ?? scores, ids, gates, ssum },
            new[] { n, g, k, bias is null ? 0 : 1, 0 });

    // One workgroup per token (baseOffset is the first token of each launch).
    internal static void LaunchDScores(IMoeKernelBackend be, int n, int d, int g, int k, IGpuBuffer o, IGpuBuffer dy,
        IGpuBuffer pos, IGpuBuffer gates, IGpuBuffer ssum, IGpuBuffer ids, IGpuBuffer ds) =>
        ChunkedGroups(be, MoeKernelTemplate.DScores, n, new[] { o, dy, pos, gates, ssum, ids, ds },
            new[] { n, d, g, k, 0 });

    /// <summary>
    /// The forward: route, sort, up-projection (h13 [NK, 2F], kept for the backward), down-projection (o [NK, D], kept),
    /// and the gated combine into y [N, D]. Writes ids/gates [NK], ssum [N], perm/pos [NK], ends [G], loads [B, G].
    /// <paramref name="bf16Weights"/>: w1, w3 and w2 hold bf16 values two per word (the backend has
    /// <see cref="IMoeKernelBackend.MoeBf16WeightGemm"/>). With bf16 weights on the cp.async-staged pair, h13 holds the
    /// SwiGLU activation [NK, F] instead (<see cref="MoeKernelTemplate.SwiGluActSuffix"/>); bf16 weights run only without
    /// a kept backward state.
    /// </summary>
    internal static void Forward(IMoeKernelBackend be, in MoeShape s, IGpuBuffer x, IGpuBuffer scores, IGpuBuffer? bias,
        IGpuBuffer w1, IGpuBuffer w3, IGpuBuffer w2, IGpuBuffer ids, IGpuBuffer gates, IGpuBuffer ssum, IGpuBuffer perm,
        IGpuBuffer pos, IGpuBuffer ends, IGpuBuffer loads, IGpuBuffer h13, IGpuBuffer o, IGpuBuffer y, bool bf16Weights = false)
    {
        if (bf16Weights && !be.MoeBf16WeightGemm)
            throw new InvalidOperationException("The backend has no bf16-weight MoE GEMMs.");
        LaunchRoute(be, s.N, s.G, s.K, scores, bias, ids, gates, ssum);
        LaunchSort(be, s, ids, perm, pos, ends, loads);
        var (up, down) = ForwardGemmKernels(be, bf16Weights, s, x, w1, w3, h13, w2);
        var upBuffers = new[] { x, perm, w1, w3, ends, h13 };
        if (!bf16Weights && be.TryLaunchMoeGemm(MoeKernelTemplate.Up, s, upBuffers)) up = MoeKernelTemplate.Up + BackendGemmSuffix;
        else Tiled(be, up, (long)Tiles(s.NK) * Tiles(2 * s.F), upBuffers, Gemm(s.NK, 2 * s.F, s.D, s));
        ForwardGemmObserver?.Invoke(up);
        var downBuffers = new[] { h13, w2, ends, o };
        if (!bf16Weights && be.TryLaunchMoeGemm(MoeKernelTemplate.Down, s, downBuffers)) down = MoeKernelTemplate.Down + BackendGemmSuffix;
        else Tiled(be, down, (long)Tiles(s.NK) * Tiles(s.D), downBuffers, Gemm(s.NK, s.D, s.F, s));
        ForwardGemmObserver?.Invoke(down);
        Elementwise(be, MoeKernelTemplate.Combine, s.N * s.D, new[] { o, pos, gates, y },
            new[] { s.N, s.D, s.K, 1, 0 });
    }

    /// <summary>
    /// The backward from dy [N, D]: the scores' gradient ds [N, G]; dh13 [NK, 2F] and dxs [NK, D] as scratch; dx [N, D];
    /// the weight gradients dw1, dw3 [G, D, F] and dw2 [G, F, D] (every element written, empty experts zero).
    /// </summary>
    internal static void Backward(IMoeKernelBackend be, in MoeShape s, IGpuBuffer dy, IGpuBuffer x, IGpuBuffer w1,
        IGpuBuffer w3, IGpuBuffer w2, IGpuBuffer ids, IGpuBuffer gates, IGpuBuffer ssum, IGpuBuffer perm, IGpuBuffer pos,
        IGpuBuffer ends, IGpuBuffer h13, IGpuBuffer o, IGpuBuffer ds, IGpuBuffer dh13, IGpuBuffer dxs, IGpuBuffer dx,
        IGpuBuffer dw1, IGpuBuffer dw3, IGpuBuffer dw2)
    {
        LaunchDScores(be, s.N, s.D, s.G, s.K, o, dy, pos, gates, ssum, ids, ds);
        var dactBuffers = new[] { dy, perm, gates, w2, ends, h13, dh13 };
        if (!be.TryLaunchMoeGemm(MoeKernelTemplate.DAct, s, dactBuffers))
            Tiled(be, GemmKernel(be, MoeKernelTemplate.DAct), (long)Tiles(s.NK) * Tiles(s.F), dactBuffers, Gemm(s.NK, s.F, s.D, s));
        var dxBuffers = new[] { dh13, w1, w3, ends, dxs };
        if (!be.TryLaunchMoeGemm(MoeKernelTemplate.DX, s, dxBuffers))
            Tiled(be, GemmKernel(be, MoeKernelTemplate.DX), (long)Tiles(s.NK) * Tiles(s.D), dxBuffers, Gemm(s.NK, s.D, 2 * s.F, s));
        Elementwise(be, MoeKernelTemplate.Combine, s.N * s.D, new[] { dxs, pos, gates, dx },
            new[] { s.N, s.D, s.K, 0, 0 });
        var wupBuffers = new[] { x, perm, dh13, ends, dw1, dw3 };
        if (!be.TryLaunchMoeGemm(MoeKernelTemplate.WUp, s, wupBuffers))
            Tiled(be, MoeKernelTemplate.WUp, (long)s.G * Tiles(s.D) * Tiles(2 * s.F), wupBuffers, Wgrad(s.D, 2 * s.F, s));
        var wdownBuffers = new[] { h13, perm, gates, dy, ends, dw2 };
        if (!be.TryLaunchMoeGemm(MoeKernelTemplate.WDown, s, wdownBuffers))
            Tiled(be, MoeKernelTemplate.WDown, (long)s.G * Tiles(s.F) * Tiles(s.D), wdownBuffers, Wgrad(s.F, s.D, s));
    }
}
