// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

// The jagged-rows grouped GEMM (IGroupedGemmBackend) as single-launch kernels (CudaGroupedGemmKernels): the offsets are
// read on the device, so a grouped GEMM is one launch whatever the number of groups. Host offsets are uploaded once per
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

    private unsafe bool LaunchGroupedRows(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, IGpuBuffer ends, bool endsAreFloat, int g,
        int m, int n, int k, bool transposeB, IGpuBuffer? bias, bool biasPerGroup,
        IGpuBuffer? gatherIndices = null, int aRows = 0, bool relu = false)
    {
        if (g <= 0 || m <= 0 || n <= 0 || k <= 0 || !EnsureGroupedGemmKernelsLoaded()
            || !_kernelCache.TryGetValue(CudaGroupedGemmKernels.ForwardName, out IntPtr kernel))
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
        const int t = CudaGroupedGemmKernels.Tile;
        uint slots = (uint)((m + t - 1) / t + g);
        uint colTiles = (uint)((n + t - 1) / t);
        LaunchKernel3D(kernel, slots, colTiles, 1, CudaGroupedGemmKernels.Threads, 1, 1, args);
        return true;
    }

    private unsafe bool LaunchGroupedWeightGrad(IGpuBuffer a, IGpuBuffer c, IGpuBuffer w, IGpuBuffer ends, bool endsAreFloat, int g,
        int m, int k, int n, IGpuBuffer? gatherIndices = null, int aRows = 0)
    {
        if (g <= 0 || m < 0 || n <= 0 || k <= 0 || !EnsureGroupedGemmKernelsLoaded()
            || !_kernelCache.TryGetValue(CudaGroupedGemmKernels.WeightGradName, out IntPtr kernel))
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
        const int t = CudaGroupedGemmKernels.Tile;
        LaunchKernel3D(kernel, (uint)g, (uint)((k + t - 1) / t), (uint)((n + t - 1) / t), CudaGroupedGemmKernels.Threads, 1, 1, args);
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
