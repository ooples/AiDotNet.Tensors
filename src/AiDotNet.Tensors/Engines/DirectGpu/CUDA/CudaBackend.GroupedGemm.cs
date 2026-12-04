// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

// The jagged-rows grouped GEMM (IGroupedGemmBackend) as single-launch kernels (CudaGroupedGemmKernels): the offsets are
// uploaded once, stream-ordered, and read on the device, so a grouped GEMM is one launch whatever the number of groups.
// Without the kernels (compilation refused) it falls back to one vendor-BLAS GEMM per group on buffer views
// (ViewGroupedGemm).
public sealed partial class CudaBackend : IGroupedGemmBackend
{
    internal const string GroupedGemmCudaModuleName = "aidn_cuda_grouped_gemm_kernels";

    private IntPtr _groupedGemmModule;
    private int _groupedGemmState; // 0 = not tried, 1 = loaded, -1 = unavailable
    private readonly object _groupedGemmLock = new();

    /// <summary>Test hook: false forces the per-group vendor-BLAS path.</summary>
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

    unsafe bool IGroupedGemmBackend.TryGroupedRowsGemm(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, int[] ends, int m, int n, int k,
        bool transposeB, IGpuBuffer? bias, bool biasPerGroup)
    {
        if (!GroupedGemmKernelsEnabled || m <= 0 || n <= 0 || k <= 0 || !ValidEnds(ends, m)
            || !EnsureGroupedGemmKernelsLoaded()
            || !_kernelCache.TryGetValue(CudaGroupedGemmKernels.ForwardName, out IntPtr kernel))
            return ViewGroupedGemm.TryForward(this, a, b, y, ends, m, n, k, transposeB, bias, biasPerGroup);

        int g = ends.Length;
        GpuBufferCapacity.Require(a, (long)m * k, nameof(a));
        GpuBufferCapacity.Require(b, (long)g * k * n, nameof(b));
        GpuBufferCapacity.Require(y, (long)m * n, nameof(y));
        if (bias is not null) GpuBufferCapacity.Require(bias, biasPerGroup ? (long)g * n : n, nameof(bias));

        using var _ = PushContext();
        using var endsBuffer = UploadGroupEnds(ends);
        IntPtr pa = a.Handle, pb = b.Handle, py = y.Handle, pe = endsBuffer.Handle;
        IntPtr pbias = bias?.Handle ?? IntPtr.Zero;
        int mm = m, nn = n, kk = k, gg = g, tb = transposeB ? 1 : 0;
        int biasMode = bias is null ? 0 : biasPerGroup ? 2 : 1;
        void** args = stackalloc void*[11];
        args[0] = &pa; args[1] = &pb; args[2] = &py; args[3] = &pe; args[4] = &pbias;
        args[5] = &mm; args[6] = &nn; args[7] = &kk; args[8] = &gg; args[9] = &tb; args[10] = &biasMode;
        const int t = CudaGroupedGemmKernels.Tile;
        uint slots = (uint)((m + t - 1) / t + g);
        uint colTiles = (uint)((n + t - 1) / t);
        LaunchKernel3D(kernel, slots, colTiles, 1, CudaGroupedGemmKernels.Threads, 1, 1, args);
        return true;
    }

    unsafe bool IGroupedGemmBackend.TryGroupedRowsWeightGrad(IGpuBuffer a, IGpuBuffer c, IGpuBuffer w, int[] ends, int m, int k, int n)
    {
        if (!GroupedGemmKernelsEnabled || m <= 0 || n <= 0 || k <= 0 || !ValidEnds(ends, m)
            || !EnsureGroupedGemmKernelsLoaded()
            || !_kernelCache.TryGetValue(CudaGroupedGemmKernels.WeightGradName, out IntPtr kernel))
            return ViewGroupedGemm.TryWeightGrad(this, a, c, w, ends, m, k, n);

        int g = ends.Length;
        GpuBufferCapacity.Require(a, (long)m * k, nameof(a));
        GpuBufferCapacity.Require(c, (long)m * n, nameof(c));
        GpuBufferCapacity.Require(w, (long)g * k * n, nameof(w));

        using var _ = PushContext();
        using var endsBuffer = UploadGroupEnds(ends);
        IntPtr pa = a.Handle, pc = c.Handle, pw = w.Handle, pe = endsBuffer.Handle;
        int mm = m, kk = k, nn = n, gg = g;
        void** args = stackalloc void*[8];
        args[0] = &pa; args[1] = &pc; args[2] = &pw; args[3] = &pe;
        args[4] = &mm; args[5] = &kk; args[6] = &nn; args[7] = &gg;
        const int t = CudaGroupedGemmKernels.Tile;
        LaunchKernel3D(kernel, (uint)g, (uint)((k + t - 1) / t), (uint)((n + t - 1) / t), CudaGroupedGemmKernels.Threads, 1, 1, args);
        return true;
    }
}
