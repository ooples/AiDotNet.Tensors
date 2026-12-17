// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Internal fused on-the-fly INT4/INT8 weight-only dequant-GEMV CUDA kernel dispatch
// for low-batch (M <= 4) serving decode. Zero intermediate buffers, zero scratch allocations
// (100% CUDA-graph-capture safe).
using System;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

public sealed partial class CudaBackend
{
    private IntPtr _quantizedGemvModule;
    private long _quantizedGemvDispatchCount;

    /// <summary>
    /// Enables or disables the fused W4A32/W8A32 serving decode GEMV CUDA kernels. Defaults to true.
    /// </summary>
    internal bool QuantizedGemvKernelsEnabled { get; set; } = true;

    internal long QuantizedGemvDispatchCount => Interlocked.Read(ref _quantizedGemvDispatchCount);

    private const int QuantizedGemvMaxM = 4;
    private const int QuantizedGemvMinKForNN = 64;

    private void CompileQuantizedGemvModule(int device)
    {
        try
        {
            _quantizedGemvModule = CompileKernelModule(
                device,
                CudaQuantizedGemvKernels.GetSource(),
                "quantized_gemv_kernels",
                CudaQuantizedGemvKernels.GetKernelNames());
        }
        catch (OutOfMemoryException)
        {
            throw;
        }
        catch (Exception ex)
        {
            _quantizedGemvModule = IntPtr.Zero;
            System.Diagnostics.Trace.TraceWarning($"CUDA quantized GEMV kernels are unavailable: {ex.Message}");
        }
    }

    private void DisposeQuantizedGemvModule()
    {
        if (_quantizedGemvModule != IntPtr.Zero)
        {
            UnloadModule(_quantizedGemvModule);
            _quantizedGemvModule = IntPtr.Zero;
        }
    }

    /// <summary>
    /// Fused W8A32 per-row NT decode GEMV:
    /// <c>C[M, N] = alpha * (A[M, K] * (W[N, K] * scales[N])^T) + beta * C[M, N]</c> for <c>1 &lt;= M &lt;= 4</c>.
    /// Allocates zero scratch memory (CUDA-graph-capture safe).
    /// </summary>
    internal unsafe bool TryQuantizedGemvW8A32PerRow(
        IGpuBuffer A,
        IGpuBuffer weightsInt8,
        IGpuBuffer scales,
        IGpuBuffer C,
        int M, int N, int K,
        bool scalesAreFp16 = false,
        float alpha = 1.0f,
        float beta = 0.0f)
    {
        if (!QuantizedGemvKernelsEnabled || _quantizedGemvModule == IntPtr.Zero)
            return false;
        if (A is null || weightsInt8 is null || scales is null || C is null)
            return false;
        if (M < 1 || M > QuantizedGemvMaxM || N <= 0 || K <= 0)
            return false;

        long scaleElemBytes = scalesAreFp16 ? 2L : 4L;
        if (A.SizeInBytes < (long)M * K * sizeof(float)
            || weightsInt8.SizeInBytes < (long)N * K
            || scales.SizeInBytes < (long)N * scaleElemBytes
            || C.SizeInBytes < (long)M * N * sizeof(float))
            return false;

        if (!_kernelCache.TryGetValue("cuda_gemv_w8a32_per_row", out var kernel))
            return false;

        using var _ = PushContext();
        IntPtr aPtr = A.Handle;
        IntPtr wPtr = weightsInt8.Handle;
        IntPtr sPtr = scales.Handle;
        IntPtr cPtr = C.Handle;
        int m = M, n = N, k = K;
        int fp16Flag = scalesAreFp16 ? 1 : 0;
        float al = alpha, be = beta;

        void** args = stackalloc void*[10];
        args[0] = &aPtr; args[1] = &wPtr; args[2] = &sPtr; args[3] = &cPtr;
        args[4] = &m; args[5] = &n; args[6] = &k;
        args[7] = &fp16Flag; args[8] = &al; args[9] = &be;

        uint gridX = (uint)(((long)N + 3) / 4); // 4 warps per block, 1 warp per output row
        LaunchKernel(kernel, gridX, 128, args);
        Interlocked.Increment(ref _quantizedGemvDispatchCount);
        return true;
    }

    /// <summary>
    /// Fused W8A32 group-wise NT decode GEMV:
    /// <c>C[M, N] = alpha * (A[M, K] * dequant(W[N, K])^T) + beta * C[M, N]</c> for <c>1 &lt;= M &lt;= 4</c>,
    /// with per-group FP32 or FP16 scales and optional per-group zero-points.
    /// Allocates zero scratch memory (CUDA-graph-capture safe).
    /// </summary>
    internal unsafe bool TryQuantizedGemvW8A32Group(
        IGpuBuffer A,
        IGpuBuffer weightsInt8,
        IGpuBuffer scales,
        IGpuBuffer? zeroPoints,
        IGpuBuffer C,
        int M, int N, int K,
        int groupSize,
        bool scalesAreFp16 = false,
        float alpha = 1.0f,
        float beta = 0.0f)
    {
        if (!QuantizedGemvKernelsEnabled || _quantizedGemvModule == IntPtr.Zero)
            return false;
        if (A is null || weightsInt8 is null || scales is null || C is null)
            return false;
        if (M < 1 || M > QuantizedGemvMaxM || N <= 0 || K <= 0 || groupSize <= 0)
            return false;

        long groupsPerRow = ((long)K + groupSize - 1) / groupSize;
        long scaleElemBytes = scalesAreFp16 ? 2L : 4L;
        long requiredScaleBytes = (long)N * groupsPerRow * scaleElemBytes;

        if (A.SizeInBytes < (long)M * K * sizeof(float)
            || weightsInt8.SizeInBytes < (long)N * K
            || scales.SizeInBytes < requiredScaleBytes
            || (zeroPoints is not null && zeroPoints.SizeInBytes < requiredScaleBytes)
            || C.SizeInBytes < (long)M * N * sizeof(float))
            return false;

        if (!_kernelCache.TryGetValue("cuda_gemv_w8a32_group", out var kernel))
            return false;

        using var _ = PushContext();
        IntPtr aPtr = A.Handle;
        IntPtr wPtr = weightsInt8.Handle;
        IntPtr sPtr = scales.Handle;
        IntPtr zpPtr = zeroPoints is not null ? zeroPoints.Handle : IntPtr.Zero;
        IntPtr cPtr = C.Handle;
        int m = M, n = N, k = K, gs = groupSize;
        int fp16Flag = scalesAreFp16 ? 1 : 0;
        float al = alpha, be = beta;

        void** args = stackalloc void*[12];
        args[0] = &aPtr; args[1] = &wPtr; args[2] = &sPtr; args[3] = &zpPtr;
        args[4] = &cPtr; args[5] = &m; args[6] = &n; args[7] = &k;
        args[8] = &gs; args[9] = &fp16Flag; args[10] = &al; args[11] = &be;

        uint gridX = (uint)(((long)N + 3) / 4); // 4 warps per block, 1 warp per output row
        LaunchKernel(kernel, gridX, 128, args);
        Interlocked.Increment(ref _quantizedGemvDispatchCount);
        return true;
    }

    /// <summary>
    /// Fused W4A32 group-wise NT decode GEMV:
    /// <c>C[M, N] = alpha * (A[M, K] * dequant(W_packed[N, ceil(K/2)])^T) + beta * C[M, N]</c> for <c>1 &lt;= M &lt;= 4</c>,
    /// reading 8 packed 4-bit nibbles per 32-bit coalesced load with per-group FP32 or FP16 scales
    /// and optional per-group zero-points. Allocates zero scratch memory (CUDA-graph-capture safe).
    /// </summary>
    internal unsafe bool TryQuantizedGemvW4A32Group(
        IGpuBuffer A,
        IGpuBuffer weightsInt4Packed,
        IGpuBuffer scales,
        IGpuBuffer? zeroPoints,
        IGpuBuffer C,
        int M, int N, int K,
        int groupSize,
        bool isSigned = true,
        bool scalesAreFp16 = false,
        float alpha = 1.0f,
        float beta = 0.0f)
    {
        if (!QuantizedGemvKernelsEnabled || _quantizedGemvModule == IntPtr.Zero)
            return false;
        if (A is null || weightsInt4Packed is null || scales is null || C is null)
            return false;
        if (M < 1 || M > QuantizedGemvMaxM || N <= 0 || K <= 0 || groupSize <= 0)
            return false;

        long packedRowBytes = ((long)K + 1) / 2;
        long groupsPerRow = ((long)K + groupSize - 1) / groupSize;
        long scaleElemBytes = scalesAreFp16 ? 2L : 4L;
        long requiredScaleBytes = (long)N * groupsPerRow * scaleElemBytes;

        if (A.SizeInBytes < (long)M * K * sizeof(float)
            || weightsInt4Packed.SizeInBytes < (long)N * packedRowBytes
            || scales.SizeInBytes < requiredScaleBytes
            || (zeroPoints is not null && zeroPoints.SizeInBytes < requiredScaleBytes)
            || C.SizeInBytes < (long)M * N * sizeof(float))
            return false;

        if (!_kernelCache.TryGetValue("cuda_gemv_w4a32_group", out var kernel))
            return false;

        using var _ = PushContext();
        IntPtr aPtr = A.Handle;
        IntPtr wPtr = weightsInt4Packed.Handle;
        IntPtr sPtr = scales.Handle;
        IntPtr zpPtr = zeroPoints is not null ? zeroPoints.Handle : IntPtr.Zero;
        IntPtr cPtr = C.Handle;
        int m = M, n = N, k = K, gs = groupSize;
        int signedFlag = isSigned ? 1 : 0;
        int fp16Flag = scalesAreFp16 ? 1 : 0;
        float al = alpha, be = beta;

        void** args = stackalloc void*[13];
        args[0] = &aPtr; args[1] = &wPtr; args[2] = &sPtr; args[3] = &zpPtr;
        args[4] = &cPtr; args[5] = &m; args[6] = &n; args[7] = &k;
        args[8] = &gs; args[9] = &signedFlag; args[10] = &fp16Flag;
        args[11] = &al; args[12] = &be;

        uint gridX = (uint)(((long)N + 3) / 4); // 4 warps per block, 1 warp per output row
        LaunchKernel(kernel, gridX, 128, args);
        Interlocked.Increment(ref _quantizedGemvDispatchCount);
        return true;
    }

    /// <summary>
    /// Auto-dispatched W8A32 NN split-K decode GEMV for <see cref="DequantGemmInt8"/> when
    /// <c>1 &lt;= M &lt;= 4</c> and <c>K &gt;= 64</c>.
    /// </summary>
    internal unsafe bool TryDequantGemvInt8NN(
        IGpuBuffer activations,
        IGpuBuffer weightsInt8,
        IGpuBuffer scales,
        IGpuBuffer output,
        int M, int K, int N,
        int groupSize, int scaleCount)
    {
        return TryLaunchDequantGemvNN(
            "cuda_gemv_w8a32_nn", activations, weightsInt8, scales, output, M, K, N, groupSize, scaleCount);
    }

    /// <summary>
    /// Auto-dispatched W4A32 NN split-K decode GEMV for <see cref="DequantGemmInt4"/> when
    /// <c>1 &lt;= M &lt;= 4</c> and <c>K &gt;= 64</c>.
    /// </summary>
    internal unsafe bool TryDequantGemvInt4NN(
        IGpuBuffer activations,
        IGpuBuffer weightsInt4Packed,
        IGpuBuffer scales,
        IGpuBuffer output,
        int M, int K, int N,
        int groupSize, int scaleCount)
    {
        return TryLaunchDequantGemvNN(
            "cuda_gemv_w4a32_nn", activations, weightsInt4Packed, scales, output, M, K, N, groupSize, scaleCount);
    }

    private unsafe bool TryLaunchDequantGemvNN(
        string kernelName,
        IGpuBuffer activations,
        IGpuBuffer weights,
        IGpuBuffer scales,
        IGpuBuffer output,
        int M, int K, int N,
        int groupSize, int scaleCount)
    {
        if (!QuantizedGemvKernelsEnabled || _quantizedGemvModule == IntPtr.Zero)
            return false;
        if (M < 1 || M > QuantizedGemvMaxM || K < QuantizedGemvMinKForNN || N <= 0)
            return false;
        if (!_kernelCache.TryGetValue(kernelName, out var kernel))
            return false;

        using var _ = PushContext();
        IntPtr aPtr = activations.Handle;
        IntPtr wPtr = weights.Handle;
        IntPtr sPtr = scales.Handle;
        IntPtr oPtr = output.Handle;
        int m = M, k = K, n = N, gs = groupSize, sc = scaleCount;

        void** args = stackalloc void*[9];
        args[0] = &aPtr; args[1] = &wPtr; args[2] = &sPtr; args[3] = &oPtr;
        args[4] = &m; args[5] = &k; args[6] = &n; args[7] = &gs; args[8] = &sc;

        uint gridX = (uint)(((long)N + 31) / 32);
        LaunchKernel2D(kernel, gridX, 1, 32, 8, args);
        Interlocked.Increment(ref _quantizedGemvDispatchCount);
        return true;
    }
}
