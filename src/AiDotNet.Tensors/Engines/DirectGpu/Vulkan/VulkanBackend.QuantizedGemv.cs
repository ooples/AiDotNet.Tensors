// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Internal fused on-the-fly INT4/INT8 weight-only dequant-GEMV Vulkan GLSL kernel dispatch
// for low-batch (M <= 4) serving decode.
using System;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

public sealed partial class VulkanBackend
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

        var pc = new uint[]
        {
            (uint)M, (uint)N, (uint)K,
            scalesAreFp16 ? 1u : 0u,
            FloatBits(alpha), FloatBits(beta)
        };
        long groups = ((long)N + 3) / 4;
        if (groups > _device.Limits.maxComputeWorkGroupCountX || groups * 128 > int.MaxValue)
            return false;
        if (!TryDispatchServingGlsl(
            VulkanQuantizedGemvKernels.GemvW8A32PerRow,
            new[] { A, weightsInt8, scales, C },
            pc,
            (int)(groups * 128),
            128))
            return false;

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

        var pc = new uint[]
        {
            (uint)M, (uint)N, (uint)K,
            (uint)groupSize,
            zeroPoints is not null ? 1u : 0u,
            scalesAreFp16 ? 1u : 0u,
            FloatBits(alpha), FloatBits(beta)
        };
        long groups = ((long)N + 3) / 4;
        if (groups > _device.Limits.maxComputeWorkGroupCountX || groups * 128 > int.MaxValue)
            return false;
        if (!TryDispatchServingGlsl(
            VulkanQuantizedGemvKernels.GemvW8A32Group,
            new[] { A, weightsInt8, scales, zeroPoints ?? scales, C },
            pc,
            (int)(groups * 128),
            128))
            return false;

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

        var pc = new uint[]
        {
            (uint)M, (uint)N, (uint)K,
            (uint)groupSize,
            isSigned ? 1u : 0u,
            zeroPoints is not null ? 1u : 0u,
            scalesAreFp16 ? 1u : 0u,
            FloatBits(alpha), FloatBits(beta)
        };
        long groups = ((long)N + 3) / 4;
        if (groups > _device.Limits.maxComputeWorkGroupCountX || groups * 128 > int.MaxValue)
            return false;
        if (!TryDispatchServingGlsl(
            VulkanQuantizedGemvKernels.GemvW4A32Group,
            new[] { A, weightsInt4Packed, scales, zeroPoints ?? scales, C },
            pc,
            (int)(groups * 128),
            128))
            return false;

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
            VulkanQuantizedGemvKernels.GemvW8A32Nn,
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
            VulkanQuantizedGemvKernels.GemvW4A32Nn,
            activations, weightsInt4Packed, scales, output, M, K, N, groupSize, scaleCount);
    }

    private bool TryLaunchDequantGemvNN(
        string glslSource,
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

        var pc = new uint[]
        {
            (uint)M, (uint)K, (uint)N, (uint)groupSize, (uint)scaleCount
        };
        long groups = ((long)N + 31) / 32;
        if (groups > _device.Limits.maxComputeWorkGroupCountX || groups * 256 > int.MaxValue)
            return false;
        if (!TryDispatchServingGlsl(
            glslSource,
            new[] { activations, weights, scales, output },
            pc,
            (int)(groups * 256),
            256))
            return false;

        Interlocked.Increment(ref _quantizedGemvDispatchCount);
        return true;
    }
}
