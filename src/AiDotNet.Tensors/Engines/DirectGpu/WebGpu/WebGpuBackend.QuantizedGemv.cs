// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Internal fused on-the-fly INT4/INT8 weight-only dequant-GEMV WebGPU WGSL kernel dispatch
// for low-batch (M <= 4) serving decode.
#if NET7_0_OR_GREATER
using System;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

public sealed partial class WebGpuBackend
{
    private long _quantizedGemvDispatchCount;

    internal bool QuantizedGemvKernelsEnabled { get; set; } = true;
    internal long QuantizedGemvDispatchCount => Interlocked.Read(ref _quantizedGemvDispatchCount);

    private const int QuantizedGemvMaxM = 4;
    private const int QuantizedGemvMinKForNN = 64;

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
        if (!QuantizedGemvKernelsEnabled || !IsAvailable)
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

        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(N),
            BitConverter.Int32BitsToSingle(K),
            BitConverter.Int32BitsToSingle(scalesAreFp16 ? 1 : 0),
            alpha,
            beta,
            0f, 0f
        };
        int groups = (int)(((long)N + 3) / 4);
        DispatchNBufferAsync(
            "QuantGemvW8PerRow",
            WebGpuQuantizedGemvKernels.GemvW8A32PerRowSource,
            "webgpu_gemv_w8a32_per_row",
            new[] { A, weightsInt8, scales, C },
            uniforms,
            checked(groups * 128)).GetAwaiter().GetResult();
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
        if (!QuantizedGemvKernelsEnabled || !IsAvailable)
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

        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(N),
            BitConverter.Int32BitsToSingle(K),
            BitConverter.Int32BitsToSingle(groupSize),
            BitConverter.Int32BitsToSingle(zeroPoints is not null ? 1 : 0),
            BitConverter.Int32BitsToSingle(scalesAreFp16 ? 1 : 0),
            alpha,
            beta
        };
        int groups = (int)(((long)N + 3) / 4);
        DispatchNBufferAsync(
            "QuantGemvW8Group",
            WebGpuQuantizedGemvKernels.GemvW8A32GroupSource,
            "webgpu_gemv_w8a32_group",
            new[] { A, weightsInt8, scales, zeroPoints ?? scales, C },
            uniforms,
            checked(groups * 128)).GetAwaiter().GetResult();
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
        if (!QuantizedGemvKernelsEnabled || !IsAvailable)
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

        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(N),
            BitConverter.Int32BitsToSingle(K),
            BitConverter.Int32BitsToSingle(groupSize),
            BitConverter.Int32BitsToSingle(isSigned ? 1 : 0),
            BitConverter.Int32BitsToSingle(zeroPoints is not null ? 1 : 0),
            BitConverter.Int32BitsToSingle(scalesAreFp16 ? 1 : 0),
            alpha,
            beta,
            0f, 0f, 0f
        };
        int groups = (int)(((long)N + 3) / 4);
        DispatchNBufferAsync(
            "QuantGemvW4Group",
            WebGpuQuantizedGemvKernels.GemvW4A32GroupSource,
            "webgpu_gemv_w4a32_group",
            new[] { A, weightsInt4Packed, scales, zeroPoints ?? scales, C },
            uniforms,
            checked(groups * 128)).GetAwaiter().GetResult();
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
            "QuantGemvW8Nn",
            WebGpuQuantizedGemvKernels.GemvW8A32NnSource,
            "webgpu_gemv_w8a32_nn",
            activations, weightsInt8, scales, output, M, K, N, groupSize, scaleCount);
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
            "QuantGemvW4Nn",
            WebGpuQuantizedGemvKernels.GemvW4A32NnSource,
            "webgpu_gemv_w4a32_nn",
            activations, weightsInt4Packed, scales, output, M, K, N, groupSize, scaleCount);
    }

    private bool TryLaunchDequantGemvNN(
        string moduleName,
        string wgslSource,
        string entryPoint,
        IGpuBuffer activations,
        IGpuBuffer weights,
        IGpuBuffer scales,
        IGpuBuffer output,
        int M, int K, int N,
        int groupSize, int scaleCount)
    {
        if (!QuantizedGemvKernelsEnabled || !IsAvailable)
            return false;
        if (M < 1 || M > QuantizedGemvMaxM || K < QuantizedGemvMinKForNN || N <= 0)
            return false;

        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(K),
            BitConverter.Int32BitsToSingle(N),
            BitConverter.Int32BitsToSingle(groupSize),
            BitConverter.Int32BitsToSingle(scaleCount),
            0f, 0f, 0f
        };
        int groups = (int)(((long)N + 31) / 32);
        DispatchNBufferAsync(
            moduleName,
            wgslSource,
            entryPoint,
            new[] { activations, weights, scales, output },
            uniforms,
            checked(groups * 256)).GetAwaiter().GetResult();
        Interlocked.Increment(ref _quantizedGemvDispatchCount);
        return true;
    }
}
#endif
