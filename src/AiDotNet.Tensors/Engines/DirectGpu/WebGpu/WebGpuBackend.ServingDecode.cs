// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Internal serving / autoregressive decode WebGPU WGSL kernel dispatch (M <= 4 GEMV, S_q == 1 Flash-Decoding GQA,
// zero-allocation KV-cache slice scatter, fused Residual-RMSNorm, and vectorized SwiGLU decode).
#if NET7_0_OR_GREATER
using System;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

public sealed partial class WebGpuBackend
{
    private long _servingDecodeGemvDispatchCount;
    private long _servingDecodeFlashAttentionDispatchCount;

    internal bool ServingDecodeKernelsEnabled { get; set; } = true;
    internal long ServingDecodeGemvDispatchCount => Interlocked.Read(ref _servingDecodeGemvDispatchCount);
    internal long ServingDecodeFlashAttentionDispatchCount => Interlocked.Read(ref _servingDecodeFlashAttentionDispatchCount);

    private const int ServingDecodeGemvMaxM = 4;
    private const int ServingDecodeGemvMinK = 256;
    private const int ServingDecodeFlashDecodeMaxHeadDim = 256;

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

        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(N),
            BitConverter.Int32BitsToSingle(K),
            alpha,
            beta,
            0f, 0f, 0f
        };

        if (transB)
        {
            int groups = (int)(((long)N + 3) / 4);
            DispatchNBufferAsync(
                "ServingDecodeGemvNt",
                WebGpuServingDecodeKernels.GemvM1NtSource,
                "webgpu_gemv_m1_nt",
                new[] { A, B, C },
                uniforms,
                checked(groups * 128)).GetAwaiter().GetResult();
            Interlocked.Increment(ref _servingDecodeGemvDispatchCount);
            return true;
        }

        int nnGroups = (int)(((long)N + 31) / 32);
        DispatchNBufferAsync(
            "ServingDecodeGemvNn",
            WebGpuServingDecodeKernels.GemvM1NnSource,
            "webgpu_gemv_m1_nn",
            new[] { A, B, C },
            uniforms,
            checked(nnGroups * 256)).GetAwaiter().GetResult();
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

        int querySize = CheckedAttentionSize(nameof(query), batch, numHeads, 1, headDim);
        int kvSize = CheckedAttentionSize(nameof(key), batch, numKVHeads, seqK, headDim);
        int outputSize = CheckedAttentionSize(nameof(output), batch, numHeads, 1, headDim);
        RequireAttentionBuffer(query, querySize, nameof(query));
        RequireAttentionBuffer(key, kvSize, nameof(key));
        RequireAttentionBuffer(value, kvSize, nameof(value));
        RequireAttentionBuffer(output, outputSize, nameof(output));

        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(batch),
            BitConverter.Int32BitsToSingle(numHeads),
            BitConverter.Int32BitsToSingle(numKVHeads),
            BitConverter.Int32BitsToSingle(seqK),
            BitConverter.Int32BitsToSingle(headDim),
            scale,
            softcap,
            0f
        };

        DispatchNBufferAsync(
            "ServingDecodeFlashGqa",
            WebGpuServingDecodeKernels.FlashDecodeGqaSource,
            "webgpu_flash_decode_gqa",
            new[] { query, key, value, output },
            uniforms,
            (int)(totalHeads * 256)).GetAwaiter().GetResult();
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

        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(batch),
            BitConverter.Int32BitsToSingle(numKVHeads),
            BitConverter.Int32BitsToSingle(maxSeqLen),
            BitConverter.Int32BitsToSingle(seqNew),
            BitConverter.Int32BitsToSingle(headDim),
            BitConverter.Int32BitsToSingle(pos),
            0f, 0f
        };

        DispatchNBufferAsync(
            "ServingDecodeKvScatter",
            WebGpuServingDecodeKernels.KvCacheScatterPairSource,
            "webgpu_kv_cache_scatter_pair",
            new[] { kNew, vNew, kCache, vCache },
            uniforms,
            checked((int)srcElements)).GetAwaiter().GetResult();
        return true;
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

        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(saveRms is not null ? 1 : 0),
            BitConverter.Int32BitsToSingle(batchSize),
            BitConverter.Int32BitsToSingle(normalizedSize),
            epsilon
        };

        DispatchNBufferAsync(
            "ServingDecodeResidualRmsNorm",
            WebGpuServingDecodeKernels.FusedResidualRmsNormSource,
            "webgpu_fused_residual_rmsnorm",
            new[] { residual, x, gamma, residualOut, normOut, saveRms ?? SharedDummyBuffer },
            uniforms,
            checked(batchSize * 256)).GetAwaiter().GetResult();
        return true;
    }

    internal bool TryServingDecodeSwiGlu(IGpuBuffer input, IGpuBuffer output, int outerSize, int halfDim)
    {
        if (!ServingDecodeKernelsEnabled || !IsAvailable)
            return false;
        if (outerSize < 1 || outerSize > ServingDecodeGemvMaxM || halfDim <= 0 || (halfDim & 3) != 0)
            return false;

        int total4 = checked(outerSize * (halfDim >> 2));
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(outerSize),
            BitConverter.Int32BitsToSingle(halfDim),
            0f, 0f
        };

        DispatchNBufferAsync(
            "ServingDecodeSwiGluVec4",
            WebGpuServingDecodeKernels.SwiGluDecodeVec4Source,
            "webgpu_swiglu_decode_vec4",
            new[] { input, output },
            uniforms,
            total4).GetAwaiter().GetResult();
        return true;
    }

    internal bool TryFusedSwiGluSplitDecode(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer output, int totalElements)
    {
        if (!ServingDecodeKernelsEnabled || !IsAvailable || totalElements <= 0)
            return false;
        if (gate.Size < totalElements || up.Size < totalElements || output.Size < totalElements)
            throw new ArgumentException("Split SwiGLU decode buffers are smaller than totalElements.");

        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(totalElements),
            0f, 0f, 0f
        };

        DispatchNBufferAsync(
            "ServingDecodeSwiGluSplit",
            WebGpuServingDecodeKernels.SwiGluSplitDecodeSource,
            "webgpu_swiglu_split_decode",
            new[] { gate, up, output },
            uniforms,
            totalElements).GetAwaiter().GetResult();
        return true;
    }
}
#endif
