// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Internal fused on-the-fly INT4/INT8 weight-only dequant-GEMV Metal kernel dispatch
// for low-batch (M <= 4) serving decode.
using System;
using System.Threading;
using MTLSize = AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalNativeBindings.MTLSize;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

public sealed partial class MetalBackend
{
    private IntPtr _quantizedGemvLibrary;
    private long _quantizedGemvDispatchCount;

    internal bool QuantizedGemvKernelsEnabled { get; set; } = true;
    internal long QuantizedGemvDispatchCount => Interlocked.Read(ref _quantizedGemvDispatchCount);

    private const int QuantizedGemvMaxM = 4;
    private const int QuantizedGemvMinKForNN = 64;

    private void CompileQuantizedGemvLibrary()
    {
        try
        {
            _quantizedGemvLibrary = _shaderLibrary.CompileLibrary("QuantizedGemv", MetalQuantizedGemvKernels.GetSource());
        }
        catch (OutOfMemoryException)
        {
            throw;
        }
        catch (Exception ex)
        {
            _quantizedGemvLibrary = IntPtr.Zero;
            System.Diagnostics.Debug.WriteLine($"Metal QuantizedGemv pre-compilation warning: {ex.Message}");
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
        if (!QuantizedGemvKernelsEnabled || _quantizedGemvLibrary == IntPtr.Zero)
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

        var pipeline = GetPipeline("QuantizedGemv", _quantizedGemvLibrary, "metal_gemv_w8a32_per_row");
        ulong groupsX = (ulong)(((long)N + 3) / 4);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(A.Handle, 0, 0);
        enc.SetBuffer(weightsInt8.Handle, 0, 1);
        enc.SetBuffer(scales.Handle, 0, 2);
        enc.SetBuffer(C.Handle, 0, 3);
        enc.SetBytes(M, 4);
        enc.SetBytes(N, 5);
        enc.SetBytes(K, 6);
        enc.SetBytes(scalesAreFp16 ? 1 : 0, 7);
        enc.SetBytes(alpha, 8);
        enc.SetBytes(beta, 9);
        enc.DispatchThreadgroups(new MTLSize(groupsX, 1, 1), new MTLSize(128, 1, 1));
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
        if (!QuantizedGemvKernelsEnabled || _quantizedGemvLibrary == IntPtr.Zero)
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

        var pipeline = GetPipeline("QuantizedGemv", _quantizedGemvLibrary, "metal_gemv_w8a32_group");
        ulong groupsX = (ulong)(((long)N + 3) / 4);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(A.Handle, 0, 0);
        enc.SetBuffer(weightsInt8.Handle, 0, 1);
        enc.SetBuffer(scales.Handle, 0, 2);
        enc.SetBuffer(zeroPoints is not null ? zeroPoints.Handle : scales.Handle, 0, 3);
        enc.SetBuffer(C.Handle, 0, 4);
        enc.SetBytes(M, 5);
        enc.SetBytes(N, 6);
        enc.SetBytes(K, 7);
        enc.SetBytes(groupSize, 8);
        enc.SetBytes(zeroPoints is not null ? 1 : 0, 9);
        enc.SetBytes(scalesAreFp16 ? 1 : 0, 10);
        enc.SetBytes(alpha, 11);
        enc.SetBytes(beta, 12);
        enc.DispatchThreadgroups(new MTLSize(groupsX, 1, 1), new MTLSize(128, 1, 1));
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
        if (!QuantizedGemvKernelsEnabled || _quantizedGemvLibrary == IntPtr.Zero)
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

        var pipeline = GetPipeline("QuantizedGemv", _quantizedGemvLibrary, "metal_gemv_w4a32_group");
        ulong groupsX = (ulong)(((long)N + 3) / 4);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(A.Handle, 0, 0);
        enc.SetBuffer(weightsInt4Packed.Handle, 0, 1);
        enc.SetBuffer(scales.Handle, 0, 2);
        enc.SetBuffer(zeroPoints is not null ? zeroPoints.Handle : scales.Handle, 0, 3);
        enc.SetBuffer(C.Handle, 0, 4);
        enc.SetBytes(M, 5);
        enc.SetBytes(N, 6);
        enc.SetBytes(K, 7);
        enc.SetBytes(groupSize, 8);
        enc.SetBytes(isSigned ? 1 : 0, 9);
        enc.SetBytes(zeroPoints is not null ? 1 : 0, 10);
        enc.SetBytes(scalesAreFp16 ? 1 : 0, 11);
        enc.SetBytes(alpha, 12);
        enc.SetBytes(beta, 13);
        enc.DispatchThreadgroups(new MTLSize(groupsX, 1, 1), new MTLSize(128, 1, 1));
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
            "metal_gemv_w8a32_nn", activations, weightsInt8, scales, output, M, K, N, groupSize, scaleCount);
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
            "metal_gemv_w4a32_nn", activations, weightsInt4Packed, scales, output, M, K, N, groupSize, scaleCount);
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
        if (!QuantizedGemvKernelsEnabled || _quantizedGemvLibrary == IntPtr.Zero)
            return false;
        if (M < 1 || M > QuantizedGemvMaxM || K < QuantizedGemvMinKForNN || N <= 0)
            return false;

        var pipeline = GetPipeline("QuantizedGemv", _quantizedGemvLibrary, kernelName);
        ulong groupsX = (ulong)(((long)N + 31) / 32);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(activations.Handle, 0, 0);
        enc.SetBuffer(weights.Handle, 0, 1);
        enc.SetBuffer(scales.Handle, 0, 2);
        enc.SetBuffer(output.Handle, 0, 3);
        enc.SetBytes(M, 4);
        enc.SetBytes(K, 5);
        enc.SetBytes(N, 6);
        enc.SetBytes(groupSize, 7);
        enc.SetBytes(scaleCount, 8);
        enc.DispatchThreadgroups(new MTLSize(groupsX, 1, 1), new MTLSize(32, 8, 1));
        Interlocked.Increment(ref _quantizedGemvDispatchCount);
        return true;
    }
}
