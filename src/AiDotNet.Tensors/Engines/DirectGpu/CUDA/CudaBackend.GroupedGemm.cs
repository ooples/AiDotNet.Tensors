// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

// The jagged-rows grouped GEMM (IGroupedGemmBackend) as single-launch kernels (CudaGroupedGemmKernels): the offsets are
// read on the device, so a grouped GEMM is one launch whatever the number of groups. Each (N, K, transB) class runs the
// tile shape that timed fastest on its first call. Host offsets are uploaded once per
// call, stream-ordered; device offsets (IDeviceOffsetsGroupedGemmBackend) are read where they are. Without the kernels
// (compilation refused) host offsets fall back to one vendor-BLAS GEMM per group on buffer views (ViewGroupedGemm).
public sealed partial class CudaBackend : IGroupedGemmBackend, IDeviceOffsetsGroupedGemmBackend
{
    internal const string GroupedGemmCudaModuleName = "aidn_cuda_grouped_gemm_kernels";

    private IntPtr _groupedGemmModule;
    private int _groupedGemmState; // 0 = not tried, 1 = loaded, -1 = unavailable
    private readonly object _groupedGemmLock = new();

    /// <summary>Test hook: false forces the per-group vendor-BLAS path for host offsets.</summary>
    internal static bool GroupedGemmKernelsEnabled { get; set; } = true;

    /// <summary>Test hook: false keeps every shape on the default tile (no tuning launches).</summary>
    internal static bool GroupedGemmAutotuneEnabled { get; set; } = true;

    /// <summary>Test hook: when set, every launch uses this tile index (clamped to the kernel's shape list).</summary>
    internal static int? GroupedGemmForcedTile { get; set; }

    /// <summary>The grouped GEMM kernel this backend launched last (tests: which tile shape actually ran).</summary>
    internal string? LastGroupedGemmKernel { get; private set; }

    // The tuned tile shape per (weight gradient?, N, K, transB): an index into CudaGroupedGemmKernels.ForwardTiles or
    // WeightGradTiles, timed on the first call outside a stream capture (a capture uses the default until then). Every
    // shape produces bit-identical results, so the choice changes speed only.
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(bool Wgrad, int N, int K, bool TransB), int> _groupedGemmTile = new();

    /// <summary>The tuned tile index for a class, or -1 if not tuned yet (tests).</summary>
    internal int GroupedGemmTileFor(bool wgrad, int n, int k, bool transB)
        => _groupedGemmTile.TryGetValue((wgrad, n, k, transB), out int i) ? i : -1;

    private const int TuneWarmup = 1, TuneBatches = 2, TuneCallsPerBatch = 3;

    // A grid the driver accepts: gridDim.y and gridDim.z are at most 65535 (gridDim.x is 2^31 - 1, far past any slot count).
    private static bool Launchable((uint X, uint Y, uint Z) grid) => grid.Y <= MaxGridDimY && grid.Z <= MaxGridDimY;

    private static (uint X, uint Y, uint Z) TileGrid(bool wgrad, int tile, int mOrK, int n, int g)
        => wgrad ? WeightGradGrid(tile, mOrK, n, g) : ForwardGrid(tile, mOrK, n, g);

    // The tile to launch: the requested one when its grid fits, else the first launchable one; -1 when none fits (the
    // caller declines, so the shape takes the unsupported-shape path). mOrK is the forward's rows or the weight
    // gradient's K.
    private int LaunchableTile(bool wgrad, int mOrK, int n, int g, int requested)
    {
        var names = wgrad ? s_weightGradNames : s_forwardNames;
        if (requested >= 0 && requested < names.Length && Launchable(TileGrid(wgrad, requested, mOrK, n, g))) return requested;
        for (int i = 0; i < names.Length; i++)
            if (_kernelCache.ContainsKey(names[i]) && Launchable(TileGrid(wgrad, i, mOrK, n, g))) return i;
        return -1;
    }

    // Times each launchable tile shape on the call's own arguments (the kernels only write their output, which the final
    // launch rewrites). Returns the fastest, or -1 when no shape fits the grid; completed is false when timing failed
    // (an event could not be created or recorded), and the caller then runs a valid tile without caching it.
    private unsafe int TimeTileShapes(string[] names, Func<int, (uint X, uint Y, uint Z)> grid, void** args, out bool completed)
    {
        IntPtr start = IntPtr.Zero, stop = IntPtr.Zero;
        int best = -1;
        for (int i = 0; i < names.Length && best < 0; i++)
            if (_kernelCache.ContainsKey(names[i]) && Launchable(grid(i))) best = i;
        float bestMs = float.MaxValue;
        completed = false;
        if (best < 0) return -1;
        try
        {
            if (CudaNativeBindings.cuEventCreate(out start, 0) != CudaResult.Success
                || CudaNativeBindings.cuEventCreate(out stop, 0) != CudaResult.Success)
                return best;
            for (int i = 0; i < names.Length; i++)
            {
                if (!_kernelCache.TryGetValue(names[i], out IntPtr kernel)) continue;
                var (gx, gy, gz) = grid(i);
                if (!Launchable((gx, gy, gz))) continue;
                for (int w = 0; w < TuneWarmup; w++)
                    LaunchKernel3D(kernel, gx, gy, gz, CudaGroupedGemmKernels.Threads, 1, 1, args);
                float ms = float.MaxValue;
                for (int batch = 0; batch < TuneBatches; batch++)
                {
                    if (CudaNativeBindings.cuEventRecord(start, _stream) != CudaResult.Success) return best;
                    for (int c = 0; c < TuneCallsPerBatch; c++)
                        LaunchKernel3D(kernel, gx, gy, gz, CudaGroupedGemmKernels.Threads, 1, 1, args);
                    if (CudaNativeBindings.cuEventRecord(stop, _stream) != CudaResult.Success
                        || CudaNativeBindings.cuEventSynchronize(stop) != CudaResult.Success
                        || CudaNativeBindings.cuEventElapsedTime(out float batchMs, start, stop) != CudaResult.Success)
                        return best;
                    ms = Math.Min(ms, batchMs);
                }
                if (ms < bestMs) { bestMs = ms; best = i; }
            }
            completed = bestMs < float.MaxValue;
            return best;
        }
        finally
        {
            if (stop != IntPtr.Zero) CudaNativeBindings.cuEventSynchronize(stop);
            if (start != IntPtr.Zero) CudaNativeBindings.cuEventDestroy(start);
            if (stop != IntPtr.Zero) CudaNativeBindings.cuEventDestroy(stop);
        }
    }

    // The tuned tile for a class; 0 (the default) while autotuning is off or the stream is capturing; -1 to tune now.
    private int TunedTile(bool wgrad, int n, int k, bool transB)
    {
        if (GroupedGemmForcedTile is int forced)
            return Math.Max(0, Math.Min(forced, (wgrad ? CudaGroupedGemmKernels.WeightGradTiles : CudaGroupedGemmKernels.ForwardTiles).Length - 1));
        if (_groupedGemmTile.TryGetValue((wgrad, n, k, transB), out int tuned)) return tuned;
        return !GroupedGemmAutotuneEnabled || IsStreamCapturing() ? 0 : -1;
    }

    private static (uint X, uint Y, uint Z) ForwardGrid(int tile, int m, int n, int g)
    {
        var s = CudaGroupedGemmKernels.ForwardTiles[tile];
        return ((uint)((m + s.BM - 1) / s.BM + g), (uint)((n + s.BN - 1) / s.BN), 1u);
    }

    private static (uint X, uint Y, uint Z) WeightGradGrid(int tile, int k, int n, int g)
    {
        var s = CudaGroupedGemmKernels.WeightGradTiles[tile];
        return ((uint)g, (uint)((k + s.BM - 1) / s.BM), (uint)((n + s.BN - 1) / s.BN));
    }

    // Separate methods so the grid closure is allocated only when a class is tuned, not on every launch. A class is
    // cached only when every launchable shape was timed; otherwise the next call times it again.
    private unsafe int TuneForward(int m, int n, int k, int g, bool transB, void** args)
    {
        int best = TimeTileShapes(s_forwardNames, i => ForwardGrid(i, m, n, g), args, out bool completed);
        if (completed) _groupedGemmTile[(false, n, k, transB)] = best;
        return best;
    }

    private unsafe int TuneWeightGrad(int k, int n, int g, void** args)
    {
        int best = TimeTileShapes(s_weightGradNames, i => WeightGradGrid(i, k, n, g), args, out bool completed);
        if (completed) _groupedGemmTile[(true, n, k, false)] = best;
        return best;
    }

    private static string[] ForwardNames()
    {
        var shapes = CudaGroupedGemmKernels.ForwardTiles;
        var names = new string[shapes.Length];
        for (int i = 0; i < shapes.Length; i++) names[i] = CudaGroupedGemmKernels.ForwardName(shapes[i]);
        return names;
    }

    private static string[] WeightGradNames()
    {
        var shapes = CudaGroupedGemmKernels.WeightGradTiles;
        var names = new string[shapes.Length];
        for (int i = 0; i < shapes.Length; i++) names[i] = CudaGroupedGemmKernels.WeightGradName(shapes[i]);
        return names;
    }

    private static readonly string[] s_forwardNames = ForwardNames();
    private static readonly string[] s_weightGradNames = WeightGradNames();

    private bool EnsureGroupedGemmKernelsLoaded()
    {
        int state = Volatile.Read(ref _groupedGemmState);
        if (state != 0) return state > 0;
        if (!IsAvailable || IsStreamCapturing()) return false;
        lock (_groupedGemmLock)
        {
            if (_groupedGemmState != 0) return _groupedGemmState > 0;
            try
            {
                using var _ = PushContext();
                CuBlasNative.CheckCudaResult(CuBlasNative.cuDeviceGet(out int cudaDevice, DeviceOrdinal), "cuDeviceGet(grouped gemm)");
                _groupedGemmModule = CompileKernelModule(cudaDevice, CudaGroupedGemmKernels.GetSource(), GroupedGemmCudaModuleName,
                    CudaGroupedGemmKernels.GetKernelNames(), useFastMath: false);
                Volatile.Write(ref _groupedGemmState, 1);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                System.Diagnostics.Trace.TraceWarning($"CUDA grouped GEMM kernels unavailable; using per-group GEMMs: {ex.Message}");
                Volatile.Write(ref _groupedGemmState, -1);
            }
            return _groupedGemmState > 0;
        }
    }

    /// <summary>The offsets on the device, uploaded on the compute stream (pinned staging) when possible.</summary>
    private IGpuBuffer UploadGroupEnds(int[] ends)
    {
        var buffer = AllocateIntBuffer(ends.Length);
        if (!TryStageUpload(buffer.Handle, ends, (ulong)ends.Length * sizeof(int)))
            UploadIntBufferInPlace(ends, buffer);
        return buffer;
    }

    private static bool ValidEnds(int[] ends, int m)
    {
        if (ends.Length == 0) return false;
        int prev = 0;
        foreach (int e in ends)
        {
            if (e < prev) return false;
            prev = e;
        }
        return prev <= m;
    }

    // Device offsets have no host copy the caller's fallback could read without a sync: inside a stream capture, a
    // decline would run the host op outside the graph, so each replay would reuse a stale output. Fail loudly instead.
    private bool DeviceOffsetKernelsReady(bool endsAreFloat)
    {
        if (EnsureGroupedGemmKernelsLoaded() || !endsAreFloat || !IsStreamCapturing()) return Volatile.Read(ref _groupedGemmState) > 0;
        throw new InvalidOperationException(
            "A CUDA grouped GEMM with device offsets ran inside a stream capture before its kernels were loaded, so it " +
            "cannot be captured. Run one grouped forward eagerly before capturing (CompilationOptions warm-up iterations " +
            "do this), or capture after the grouped GEMM kernels compiled.");
    }

    private unsafe bool LaunchGroupedRows(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, IGpuBuffer ends, bool endsAreFloat, int g,
        int m, int n, int k, bool transposeB, IGpuBuffer? bias, bool biasPerGroup,
        IGpuBuffer? gatherIndices = null, int aRows = 0, bool relu = false)
    {
        if (g <= 0 || m <= 0 || n <= 0 || k <= 0 || !DeviceOffsetKernelsReady(endsAreFloat)
            || !_kernelCache.ContainsKey(s_forwardNames[0]))
            return false;
        if (gatherIndices is not null && aRows <= 0) return false;
        GpuBufferCapacity.Require(a, (long)(gatherIndices is null ? m : aRows) * k, nameof(a));
        if (gatherIndices is not null) GpuBufferCapacity.Require(gatherIndices, m, nameof(gatherIndices));
        GpuBufferCapacity.Require(b, (long)g * k * n, nameof(b));
        GpuBufferCapacity.Require(y, (long)m * n, nameof(y));
        GpuBufferCapacity.Require(ends, g, nameof(ends));
        if (bias is not null) GpuBufferCapacity.Require(bias, biasPerGroup ? (long)g * n : n, nameof(bias));

        using var _ = PushContext();
        IntPtr pa = a.Handle, pb = b.Handle, py = y.Handle, pe = ends.Handle;
        IntPtr pbias = bias?.Handle ?? IntPtr.Zero;
        int mm = m, nn = n, kk = k, gg = g, tb = transposeB ? 1 : 0;
        int biasMode = bias is null ? 0 : biasPerGroup ? 2 : 1, endsFloat = endsAreFloat ? 1 : 0;
        IntPtr pidx = gatherIndices?.Handle ?? IntPtr.Zero;
        int rowsA = gatherIndices is null ? m : aRows, act = relu ? 1 : 0;
        void** args = stackalloc void*[15];
        args[0] = &pa; args[1] = &pb; args[2] = &py; args[3] = &pe; args[4] = &pbias;
        args[5] = &mm; args[6] = &nn; args[7] = &kk; args[8] = &gg; args[9] = &tb; args[10] = &biasMode; args[11] = &endsFloat;
        args[12] = &pidx; args[13] = &rowsA; args[14] = &act;
        int tile = TunedTile(false, n, k, transposeB);
        if (tile < 0) tile = TuneForward(m, n, k, g, transposeB, args);
        // A forced, cached or default tile whose grid does not fit this shape gives way to one that does.
        tile = LaunchableTile(false, m, n, g, tile);
        if (tile < 0 || !_kernelCache.TryGetValue(s_forwardNames[tile], out IntPtr kernel)) return false;
        var (gx, gy, gz) = ForwardGrid(tile, m, n, g);
        LaunchKernel3D(kernel, gx, gy, gz, CudaGroupedGemmKernels.Threads, 1, 1, args);
        LastGroupedGemmKernel = s_forwardNames[tile];
        return true;
    }

    private unsafe bool LaunchGroupedWeightGrad(IGpuBuffer a, IGpuBuffer c, IGpuBuffer w, IGpuBuffer ends, bool endsAreFloat, int g,
        int m, int k, int n, IGpuBuffer? gatherIndices = null, int aRows = 0)
    {
        if (g <= 0 || m < 0 || n <= 0 || k <= 0 || !DeviceOffsetKernelsReady(endsAreFloat)
            || !_kernelCache.ContainsKey(s_weightGradNames[0]))
            return false;
        if (gatherIndices is not null && aRows <= 0) return false;
        GpuBufferCapacity.Require(a, (long)(gatherIndices is null ? m : aRows) * k, nameof(a));
        if (gatherIndices is not null) GpuBufferCapacity.Require(gatherIndices, m, nameof(gatherIndices));
        GpuBufferCapacity.Require(c, (long)m * n, nameof(c));
        GpuBufferCapacity.Require(w, (long)g * k * n, nameof(w));
        GpuBufferCapacity.Require(ends, g, nameof(ends));

        using var _ = PushContext();
        IntPtr pa = a.Handle, pc = c.Handle, pw = w.Handle, pe = ends.Handle;
        int mm = m, kk = k, nn = n, gg = g, endsFloat = endsAreFloat ? 1 : 0;
        IntPtr pidx = gatherIndices?.Handle ?? IntPtr.Zero;
        int rowsA = gatherIndices is null ? m : aRows;
        void** args = stackalloc void*[11];
        args[0] = &pa; args[1] = &pc; args[2] = &pw; args[3] = &pe;
        args[4] = &mm; args[5] = &kk; args[6] = &nn; args[7] = &gg; args[8] = &endsFloat; args[9] = &pidx; args[10] = &rowsA;
        int tile = TunedTile(true, n, k, false);
        if (tile < 0) tile = TuneWeightGrad(k, n, g, args);
        tile = LaunchableTile(true, k, n, g, tile);
        if (tile < 0 || !_kernelCache.TryGetValue(s_weightGradNames[tile], out IntPtr kernel)) return false;
        var (gx, gy, gz) = WeightGradGrid(tile, k, n, g);
        LaunchKernel3D(kernel, gx, gy, gz, CudaGroupedGemmKernels.Threads, 1, 1, args);
        LastGroupedGemmKernel = s_weightGradNames[tile];
        return true;
    }

    bool IGroupedGemmBackend.TryGroupedRowsGemm(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, int[] ends, int m, int n, int k,
        bool transposeB, IGpuBuffer? bias, bool biasPerGroup)
    {
        if (GroupedGemmKernelsEnabled && m > 0 && n > 0 && k > 0 && ValidEnds(ends, m) && EnsureGroupedGemmKernelsLoaded())
        {
            using var endsBuffer = UploadGroupEnds(ends);
            if (LaunchGroupedRows(a, b, y, endsBuffer, false, ends.Length, m, n, k, transposeB, bias, biasPerGroup))
                return true;
        }
        return ViewGroupedGemm.TryForward(this, a, b, y, ends, m, n, k, transposeB, bias, biasPerGroup);
    }

    bool IGroupedGemmBackend.TryGroupedRowsWeightGrad(IGpuBuffer a, IGpuBuffer c, IGpuBuffer w, int[] ends, int m, int k, int n)
    {
        if (GroupedGemmKernelsEnabled && m > 0 && n > 0 && k > 0 && ValidEnds(ends, m) && EnsureGroupedGemmKernelsLoaded())
        {
            using var endsBuffer = UploadGroupEnds(ends);
            if (LaunchGroupedWeightGrad(a, c, w, endsBuffer, false, ends.Length, m, k, n))
                return true;
        }
        return ViewGroupedGemm.TryWeightGrad(this, a, c, w, ends, m, k, n);
    }

    bool IDeviceOffsetsGroupedGemmBackend.TryGroupedRowsGemmFloatEnds(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, IGpuBuffer floatEnds,
        int groups, int m, int n, int k, bool transposeB, IGpuBuffer? gatherIndices, int aRows, bool relu)
        => LaunchGroupedRows(a, b, y, floatEnds, true, groups, m, n, k, transposeB, null, false, gatherIndices, aRows, relu);

    bool IDeviceOffsetsGroupedGemmBackend.TryGroupedRowsWeightGradFloatEnds(IGpuBuffer a, IGpuBuffer c, IGpuBuffer w, IGpuBuffer floatEnds,
        int groups, int m, int k, int n, IGpuBuffer? gatherIndices, int aRows)
        => LaunchGroupedWeightGrad(a, c, w, floatEnds, true, groups, m, k, n, gatherIndices, aRows);
}
