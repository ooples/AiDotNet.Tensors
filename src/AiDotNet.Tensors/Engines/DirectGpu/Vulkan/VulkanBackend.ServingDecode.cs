// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Internal serving / autoregressive decode Vulkan GLSL kernel dispatch (M <= 4 GEMV, S_q == 1 Flash-Decoding GQA,
// zero-allocation KV-cache slice scatter, fused Residual-RMSNorm, and vectorized SwiGLU decode).
using System;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

public sealed partial class VulkanBackend
{
    private long _servingDecodeGemvDispatchCount;
    private long _servingDecodeFlashAttentionDispatchCount;

    internal bool ServingDecodeKernelsEnabled { get; set; } = true;
    internal long ServingDecodeGemvDispatchCount => Interlocked.Read(ref _servingDecodeGemvDispatchCount);
    internal long ServingDecodeFlashAttentionDispatchCount => Interlocked.Read(ref _servingDecodeFlashAttentionDispatchCount);

    private const int ServingDecodeGemvMaxM = 4;
    private const int ServingDecodeGemvMinK = 256;
    private const int ServingDecodeFlashDecodeMaxHeadDim = 256;

    private bool TryDispatchServingGlsl(
        string glslSource,
        IGpuBuffer[] buffers,
        uint[] pushConstants,
        int dispatchSize,
        int workgroupSize)
    {
        if (dispatchSize <= 0 || workgroupSize <= 0)
            return false;
        uint wgCount = CalculateWorkgroupCount(dispatchSize, workgroupSize);
        if (wgCount > _device.Limits.maxComputeWorkGroupCountX)
            return false;
        uint pcSize = (uint)(pushConstants.Length * sizeof(uint));
        var pipeline = GetOrCreateGlslPipeline(glslSource, buffers.Length, pcSize);
        if (pipeline is null)
            return false;

        var storages = new VulkanBuffer[buffers.Length];
        for (int i = 0; i < buffers.Length; i++)
            storages[i] = AsVulkan(buffers[i]).Storage;

        var threadRes = _device.AcquireThreadResources();
        lock (_computeLock)
        {
            pipeline.UpdateDescriptorSet(storages);
            RecordAndExecuteWithPushData(pipeline, dispatchSize, pushConstants, pcSize, threadRes, workgroupSize);
        }
        return true;
    }

    internal bool TryServingDecodeGemv(
        IGpuBuffer A, IGpuBuffer B, IGpuBuffer C,
        int M, int N, int K, bool transB, float alpha, float beta)
    {
        if (!ServingDecodeKernelsEnabled || !IsAvailable)
            return false;
        if (M < 1 || M > ServingDecodeGemvMaxM || K < ServingDecodeGemvMinK || N <= 0)
            return false;
        if (!(alpha > 0f || alpha < 0f))
            return false;

        var pc = new uint[]
        {
            (uint)M, (uint)N, (uint)K,
            FloatBits(alpha), FloatBits(beta)
        };

        if (transB)
        {
            long groups = ((long)N + 3) / 4;
            if (groups > _device.Limits.maxComputeWorkGroupCountX || groups * 128 > int.MaxValue)
                return false;
            if (!TryDispatchServingGlsl(VulkanServingDecodeKernels.GemvM1Nt, new[] { A, B, C }, pc, (int)(groups * 128), 128))
                return false;
            Interlocked.Increment(ref _servingDecodeGemvDispatchCount);
            return true;
        }

        long nnGroups = ((long)N + 31) / 32;
        if (nnGroups > _device.Limits.maxComputeWorkGroupCountX || nnGroups * 256 > int.MaxValue)
            return false;
        if (!TryDispatchServingGlsl(VulkanServingDecodeKernels.GemvM1Nn, new[] { A, B, C }, pc, (int)(nnGroups * 256), 256))
            return false;
        Interlocked.Increment(ref _servingDecodeGemvDispatchCount);
        return true;
    }

    internal bool TryFlashDecodeGqa(
        IGpuBuffer query, IGpuBuffer key, IGpuBuffer value, IGpuBuffer output,
        int batch, int numHeads, int numKVHeads, int seqK, int headDim, float scale, float softcap)
    {
        if (!ServingDecodeKernelsEnabled || !IsAvailable)
            return false;
        if (batch <= 0 || numHeads <= 0 || numKVHeads <= 0 || seqK <= 0
            || headDim <= 0 || headDim > ServingDecodeFlashDecodeMaxHeadDim
            || (numHeads % numKVHeads) != 0)
            return false;

        long totalHeads = (long)batch * numHeads;
        if (totalHeads * 256 > int.MaxValue)
            return false;

        var pc = new uint[]
        {
            (uint)batch, (uint)numHeads, (uint)numKVHeads,
            (uint)seqK, (uint)headDim,
            FloatBits(scale), FloatBits(softcap)
        };
        if (!TryDispatchServingGlsl(
            VulkanServingDecodeKernels.FlashDecodeGqa,
            new[] { query, key, value, output },
            pc,
            (int)(totalHeads * 256),
            256))
            return false;

        Interlocked.Increment(ref _servingDecodeFlashAttentionDispatchCount);
        return true;
    }

    internal bool TryKvCacheScatterPair(
        IGpuBuffer kNew, IGpuBuffer vNew, IGpuBuffer kCache, IGpuBuffer vCache,
        int batch, int numKVHeads, int maxSeqLen, int seqNew, int headDim, int pos)
    {
        if (!ServingDecodeKernelsEnabled || !IsAvailable)
            return false;
        if (batch <= 0 || numKVHeads <= 0 || maxSeqLen <= 0 || seqNew <= 0 || headDim <= 0)
            return false;
        if (pos < 0 || (long)pos + seqNew > maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), "KV-cache scatter range exceeds maxSeqLen.");

        long srcElements = (long)batch * numKVHeads * seqNew * headDim;
        long cacheElements = (long)batch * numKVHeads * maxSeqLen * headDim;
        if (kNew.Size < srcElements || vNew.Size < srcElements
            || kCache.Size < cacheElements || vCache.Size < cacheElements)
            throw new ArgumentException("KV-cache scatter buffers are smaller than the requested extents.");

        var pc = new uint[]
        {
            (uint)batch, (uint)numKVHeads, (uint)maxSeqLen,
            (uint)seqNew, (uint)headDim, (uint)pos
        };
        return TryDispatchServingGlsl(
            VulkanServingDecodeKernels.KvCacheScatterPair,
            new[] { kNew, vNew, kCache, vCache },
            pc,
            checked((int)srcElements),
            256);
    }

    internal bool TryFusedResidualRmsNorm(
        IGpuBuffer residual, IGpuBuffer x, IGpuBuffer gamma,
        IGpuBuffer residualOut, IGpuBuffer normOut, IGpuBuffer? saveRms,
        int batchSize, int normalizedSize, float epsilon)
    {
        if (!ServingDecodeKernelsEnabled || !IsAvailable || batchSize <= 0 || normalizedSize <= 0)
            return false;

        long elements = (long)batchSize * normalizedSize;
        if (residual.Size < elements || x.Size < elements || residualOut.Size < elements
            || normOut.Size < elements || gamma.Size < normalizedSize
            || (saveRms is not null && saveRms.Size < batchSize))
            throw new ArgumentException("Fused residual RMSNorm buffers are smaller than the requested extents.");

        var pc = new uint[]
        {
            saveRms is not null ? 1u : 0u,
            (uint)batchSize,
            (uint)normalizedSize,
            FloatBits(epsilon)
        };
        return TryDispatchServingGlsl(
            VulkanServingDecodeKernels.FusedResidualRmsNorm,
            new[] { residual, x, gamma, residualOut, normOut, saveRms ?? normOut },
            pc,
            checked(batchSize * 256),
            256);
    }

    internal bool TryServingDecodeSwiGlu(IGpuBuffer input, IGpuBuffer output, int outerSize, int halfDim)
    {
        if (!ServingDecodeKernelsEnabled || !IsAvailable)
            return false;
        if (outerSize < 1 || outerSize > ServingDecodeGemvMaxM || halfDim <= 0 || (halfDim & 3) != 0)
            return false;

        int total4 = checked(outerSize * (halfDim >> 2));
        var pc = new uint[] { (uint)outerSize, (uint)halfDim };
        return TryDispatchServingGlsl(
            VulkanServingDecodeKernels.SwiGluDecodeVec4,
            new[] { input, output },
            pc,
            total4,
            256);
    }

    internal bool TryFusedSwiGluSplitDecode(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer output, int totalElements)
    {
        if (!ServingDecodeKernelsEnabled || !IsAvailable || totalElements <= 0)
            return false;
        if (gate.Size < totalElements || up.Size < totalElements || output.Size < totalElements)
            throw new ArgumentException("Split SwiGLU decode buffers are smaller than totalElements.");

        var pc = new uint[] { (uint)totalElements };
        return TryDispatchServingGlsl(
            VulkanServingDecodeKernels.SwiGluSplitDecode,
            new[] { gate, up, output },
            pc,
            totalElements,
            256);
    }
}
