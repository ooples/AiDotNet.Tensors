// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Internal fused on-the-fly INT4/INT8 weight-only dequant-GEMV OpenCL kernel dispatch
// for low-batch (M <= 4) serving decode.
using System;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

public sealed partial class OpenClBackend
{
    private bool _quantizedGemvLoaded;
    private long _quantizedGemvDispatchCount;

    internal bool QuantizedGemvKernelsEnabled { get; set; } = true;
    internal long QuantizedGemvDispatchCount => Interlocked.Read(ref _quantizedGemvDispatchCount);

    private const int QuantizedGemvMaxM = 4;
    private const int QuantizedGemvMinKForNN = 64;

    private void CompileQuantizedGemvKernels(string buildOptions)
    {
        if (_context is null)
            return;
        try
        {
            var program = CompileOrLoadCached(
                OpenClQuantizedGemvKernels.GetSource(),
                buildOptions,
                "Quantized GEMV kernels");
            _programs.Add(program);
            foreach (var name in OpenClQuantizedGemvKernels.GetKernelNames())
            {
                _kernelCache[name] = new DirectOpenClKernel(_context, program, name);
            }
            _quantizedGemvLoaded = true;
        }
        catch (OutOfMemoryException)
        {
            throw;
        }
        catch (Exception ex)
        {
            _quantizedGemvLoaded = false;
            WriteDiag($"[OpenClBackend] Quantized GEMV kernels unavailable: {ex.Message}");
        }
    }

    internal bool TryQuantizedGemvW8A32PerRow(
        IGpuBuffer A,
        IGpuBuffer weightsInt8,
        IGpuBuffer scales,
        IGpuBuffer C,
        int M, int N, int K,
        bool scalesAreFp16 = false,
        float alpha = 1.0f,
        float beta = 0.0f)
    {
        if (_context is null || !QuantizedGemvKernelsEnabled || !_quantizedGemvLoaded)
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

        if (!_kernelCache.TryGetValue("ocl_gemv_w8a32_per_row", out var kernel)
            || !FitsFixedWorkGroup(kernel, 128))
            return false;

        kernel.SetArg(0, A.Handle);
        kernel.SetArg(1, weightsInt8.Handle);
        kernel.SetArg(2, scales.Handle);
        kernel.SetArg(3, C.Handle);
        kernel.SetArg(4, M);
        kernel.SetArg(5, N);
        kernel.SetArg(6, K);
        kernel.SetArg(7, scalesAreFp16 ? 1 : 0);
        kernel.SetArg(8, alpha);
        kernel.SetArg(9, beta);

        int groups = (int)(((long)N + 3) / 4);
        kernel.Execute1D(checked(groups * 128), 128);
        Interlocked.Increment(ref _quantizedGemvDispatchCount);
        return true;
    }

    internal bool TryQuantizedGemvW8A32Group(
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
        if (_context is null || !QuantizedGemvKernelsEnabled || !_quantizedGemvLoaded)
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

        if (!_kernelCache.TryGetValue("ocl_gemv_w8a32_group", out var kernel)
            || !FitsFixedWorkGroup(kernel, 128))
            return false;

        kernel.SetArg(0, A.Handle);
        kernel.SetArg(1, weightsInt8.Handle);
        kernel.SetArg(2, scales.Handle);
        kernel.SetArg(3, zeroPoints is not null ? zeroPoints.Handle : scales.Handle);
        kernel.SetArg(4, C.Handle);
        kernel.SetArg(5, M);
        kernel.SetArg(6, N);
        kernel.SetArg(7, K);
        kernel.SetArg(8, groupSize);
        kernel.SetArg(9, zeroPoints is not null ? 1 : 0);
        kernel.SetArg(10, scalesAreFp16 ? 1 : 0);
        kernel.SetArg(11, alpha);
        kernel.SetArg(12, beta);

        int groups = (int)(((long)N + 3) / 4);
        kernel.Execute1D(checked(groups * 128), 128);
        Interlocked.Increment(ref _quantizedGemvDispatchCount);
        return true;
    }

    internal bool TryQuantizedGemvW4A32Group(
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
        if (_context is null || !QuantizedGemvKernelsEnabled || !_quantizedGemvLoaded)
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

        if (!_kernelCache.TryGetValue("ocl_gemv_w4a32_group", out var kernel)
            || !FitsFixedWorkGroup(kernel, 128))
            return false;

        kernel.SetArg(0, A.Handle);
        kernel.SetArg(1, weightsInt4Packed.Handle);
        kernel.SetArg(2, scales.Handle);
        kernel.SetArg(3, zeroPoints is not null ? zeroPoints.Handle : scales.Handle);
        kernel.SetArg(4, C.Handle);
        kernel.SetArg(5, M);
        kernel.SetArg(6, N);
        kernel.SetArg(7, K);
        kernel.SetArg(8, groupSize);
        kernel.SetArg(9, isSigned ? 1 : 0);
        kernel.SetArg(10, zeroPoints is not null ? 1 : 0);
        kernel.SetArg(11, scalesAreFp16 ? 1 : 0);
        kernel.SetArg(12, alpha);
        kernel.SetArg(13, beta);

        int groups = (int)(((long)N + 3) / 4);
        kernel.Execute1D(checked(groups * 128), 128);
        Interlocked.Increment(ref _quantizedGemvDispatchCount);
        return true;
    }

    internal bool TryDequantGemvInt8NN(
        IGpuBuffer activations,
        IGpuBuffer weightsInt8,
        IGpuBuffer scales,
        IGpuBuffer output,
        int M, int K, int N,
        int groupSize, int scaleCount)
    {
        return TryLaunchDequantGemvNN(
            "ocl_gemv_w8a32_nn", activations, weightsInt8, scales, output, M, K, N, groupSize, scaleCount);
    }

    internal bool TryDequantGemvInt4NN(
        IGpuBuffer activations,
        IGpuBuffer weightsInt4Packed,
        IGpuBuffer scales,
        IGpuBuffer output,
        int M, int K, int N,
        int groupSize, int scaleCount)
    {
        return TryLaunchDequantGemvNN(
            "ocl_gemv_w4a32_nn", activations, weightsInt4Packed, scales, output, M, K, N, groupSize, scaleCount);
    }

    private bool TryLaunchDequantGemvNN(
        string kernelName,
        IGpuBuffer activations,
        IGpuBuffer weights,
        IGpuBuffer scales,
        IGpuBuffer output,
        int M, int K, int N,
        int groupSize, int scaleCount)
    {
        if (_context is null || !QuantizedGemvKernelsEnabled || !_quantizedGemvLoaded)
            return false;
        if (M < 1 || M > QuantizedGemvMaxM || K < QuantizedGemvMinKForNN || N <= 0)
            return false;
        if (!_kernelCache.TryGetValue(kernelName, out var kernel)
            || !FitsFixedWorkGroup(kernel, 32, 8))
            return false;

        kernel.SetArg(0, activations.Handle);
        kernel.SetArg(1, weights.Handle);
        kernel.SetArg(2, scales.Handle);
        kernel.SetArg(3, output.Handle);
        kernel.SetArg(4, M);
        kernel.SetArg(5, K);
        kernel.SetArg(6, N);
        kernel.SetArg(7, groupSize);
        kernel.SetArg(8, scaleCount);

        int groupsX = (int)(((long)N + 31) / 32);
        kernel.Execute2D(checked(groupsX * 32), 8, 32, 8);
        Interlocked.Increment(ref _quantizedGemvDispatchCount);
        return true;
    }
}
