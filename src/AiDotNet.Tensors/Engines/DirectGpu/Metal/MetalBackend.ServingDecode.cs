// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Internal serving / autoregressive decode Metal kernel dispatch (M <= 4 GEMV, S_q == 1 Flash-Decoding GQA,
// zero-allocation KV-cache slice scatter, fused Residual-RMSNorm, and vectorized SwiGLU decode).
using System;
using System.Threading;
using MTLSize = AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalNativeBindings.MTLSize;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

public sealed partial class MetalBackend
{
    private IntPtr _servingDecodeLibrary;
    private long _servingDecodeGemvDispatchCount;
    private long _servingDecodeFlashAttentionDispatchCount;

    internal bool ServingDecodeKernelsEnabled { get; set; } = true;
    internal long ServingDecodeGemvDispatchCount => Interlocked.Read(ref _servingDecodeGemvDispatchCount);
    internal long ServingDecodeFlashAttentionDispatchCount => Interlocked.Read(ref _servingDecodeFlashAttentionDispatchCount);

    private const int ServingDecodeGemvMaxM = 4;
    private const int ServingDecodeGemvMinK = 256;
    private const int ServingDecodeFlashDecodeMaxHeadDim = 256;

    private void CompileServingDecodeLibrary()
    {
        try
        {
            _servingDecodeLibrary = _shaderLibrary.CompileLibrary("ServingDecode", MetalServingDecodeKernels.GetSource());
        }
        catch (OutOfMemoryException)
        {
            throw;
        }
        catch (Exception ex)
        {
            _servingDecodeLibrary = IntPtr.Zero;
            System.Diagnostics.Debug.WriteLine($"Metal ServingDecode pre-compilation warning: {ex.Message}");
        }
    }

    internal bool TryServingDecodeGemv(
        IGpuBuffer A, IGpuBuffer B, IGpuBuffer C,
        int M, int N, int K, bool transB, float alpha, float beta)
    {
        if (!ServingDecodeKernelsEnabled || _servingDecodeLibrary == IntPtr.Zero)
            return false;
        if (M < 1 || M > ServingDecodeGemvMaxM || K < ServingDecodeGemvMinK || N <= 0)
            return false;

        if (transB)
        {
            var pipeline = GetPipeline("ServingDecode", _servingDecodeLibrary, "metal_gemv_m1_nt");
            ulong groupsX = (ulong)(((long)N + 3) / 4);
            using var enc = _commandQueue.CreateScopedComputeEncoder();
            enc.SetPipelineState(pipeline.Handle);
            enc.SetBuffer(A.Handle, 0, 0);
            enc.SetBuffer(B.Handle, 0, 1);
            enc.SetBuffer(C.Handle, 0, 2);
            enc.SetBytes(M, 3);
            enc.SetBytes(N, 4);
            enc.SetBytes(K, 5);
            enc.SetBytes(alpha, 6);
            enc.SetBytes(beta, 7);
            enc.DispatchThreadgroups(new MTLSize(groupsX, 1, 1), new MTLSize(128, 1, 1));
            Interlocked.Increment(ref _servingDecodeGemvDispatchCount);
            return true;
        }

        var nnPipeline = GetPipeline("ServingDecode", _servingDecodeLibrary, "metal_gemv_m1_nn");
        ulong nnGroupsX = (ulong)(((long)N + 31) / 32);
        using (var enc = _commandQueue.CreateScopedComputeEncoder())
        {
            enc.SetPipelineState(nnPipeline.Handle);
            enc.SetBuffer(A.Handle, 0, 0);
            enc.SetBuffer(B.Handle, 0, 1);
            enc.SetBuffer(C.Handle, 0, 2);
            enc.SetBytes(M, 3);
            enc.SetBytes(N, 4);
            enc.SetBytes(K, 5);
            enc.SetBytes(alpha, 6);
            enc.SetBytes(beta, 7);
            enc.DispatchThreadgroups(new MTLSize(nnGroupsX, 1, 1), new MTLSize(32, 8, 1));
        }

        Interlocked.Increment(ref _servingDecodeGemvDispatchCount);
        return true;
    }

    internal bool TryFlashDecodeGqa(
        IGpuBuffer query, IGpuBuffer key, IGpuBuffer value, IGpuBuffer output,
        int batch, int numHeads, int numKVHeads, int seqK, int headDim, float scale, float softcap)
    {
        if (!ServingDecodeKernelsEnabled || _servingDecodeLibrary == IntPtr.Zero)
            return false;
        if (batch <= 0 || numHeads <= 0 || numKVHeads <= 0 || seqK <= 0
            || headDim <= 0 || headDim > ServingDecodeFlashDecodeMaxHeadDim
            || (numHeads % numKVHeads) != 0)
            return false;

        long totalHeads = (long)batch * numHeads;
        if (totalHeads > int.MaxValue)
            return false;

        var pipeline = GetPipeline("ServingDecode", _servingDecodeLibrary, "metal_flash_decode_gqa");
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(query.Handle, 0, 0);
        enc.SetBuffer(key.Handle, 0, 1);
        enc.SetBuffer(value.Handle, 0, 2);
        enc.SetBuffer(output.Handle, 0, 3);
        enc.SetBytes(batch, 4);
        enc.SetBytes(numHeads, 5);
        enc.SetBytes(numKVHeads, 6);
        enc.SetBytes(seqK, 7);
        enc.SetBytes(headDim, 8);
        enc.SetBytes(scale, 9);
        enc.SetBytes(softcap, 10);
        enc.DispatchThreadgroups(new MTLSize((ulong)totalHeads, 1, 1), new MTLSize(256, 1, 1));
        Interlocked.Increment(ref _servingDecodeFlashAttentionDispatchCount);
        return true;
    }

    internal bool TryKvCacheScatterPair(
        IGpuBuffer kNew, IGpuBuffer vNew, IGpuBuffer kCache, IGpuBuffer vCache,
        int batch, int numKVHeads, int maxSeqLen, int seqNew, int headDim, int pos)
    {
        if (!IsAvailable || _servingDecodeLibrary == IntPtr.Zero)
            return false;
        if (batch <= 0 || numKVHeads <= 0 || maxSeqLen <= 0 || seqNew <= 0 || headDim <= 0)
            return false;
        if (pos < 0 || pos + seqNew > maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), "KV-cache scatter range exceeds maxSeqLen.");

        long srcElements = (long)batch * numKVHeads * seqNew * headDim;
        long cacheElements = (long)batch * numKVHeads * maxSeqLen * headDim;
        if (kNew.Size < srcElements || vNew.Size < srcElements
            || kCache.Size < cacheElements || vCache.Size < cacheElements)
            throw new ArgumentException("KV-cache scatter buffers are smaller than the requested extents.");

        var pipeline = GetPipeline("ServingDecode", _servingDecodeLibrary, "metal_kv_cache_scatter_pair");
        var (grid, tpg) = pipeline.Calculate1DDispatch((int)srcElements);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(kNew.Handle, 0, 0);
        enc.SetBuffer(vNew.Handle, 0, 1);
        enc.SetBuffer(kCache.Handle, 0, 2);
        enc.SetBuffer(vCache.Handle, 0, 3);
        enc.SetBytes(batch, 4);
        enc.SetBytes(numKVHeads, 5);
        enc.SetBytes(maxSeqLen, 6);
        enc.SetBytes(seqNew, 7);
        enc.SetBytes(headDim, 8);
        enc.SetBytes(pos, 9);
        enc.DispatchThreadgroups(grid, tpg);
        return true;
    }

    internal bool TryFusedResidualRmsNorm(
        IGpuBuffer residual, IGpuBuffer x, IGpuBuffer gamma,
        IGpuBuffer residualOut, IGpuBuffer normOut, IGpuBuffer? saveRms,
        int batchSize, int normalizedSize, float epsilon)
    {
        if (!IsAvailable || _servingDecodeLibrary == IntPtr.Zero)
            return false;
        if (batchSize <= 0 || normalizedSize <= 0)
            return false;

        long elements = (long)batchSize * normalizedSize;
        if (residual.Size < elements || x.Size < elements || residualOut.Size < elements
            || normOut.Size < elements || gamma.Size < normalizedSize
            || (saveRms is not null && saveRms.Size < batchSize))
            throw new ArgumentException("Fused residual RMSNorm buffers are smaller than the requested extents.");

        var pipeline = GetPipeline("ServingDecode", _servingDecodeLibrary, "metal_fused_residual_rmsnorm");
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(residual.Handle, 0, 0);
        enc.SetBuffer(x.Handle, 0, 1);
        enc.SetBuffer(gamma.Handle, 0, 2);
        enc.SetBuffer(residualOut.Handle, 0, 3);
        enc.SetBuffer(normOut.Handle, 0, 4);
        enc.SetBuffer(saveRms is not null ? saveRms.Handle : normOut.Handle, 0, 5);
        enc.SetBytes(saveRms is not null ? 1 : 0, 6);
        enc.SetBytes(batchSize, 7);
        enc.SetBytes(normalizedSize, 8);
        enc.SetBytes(epsilon, 9);
        enc.DispatchThreadgroups(new MTLSize((ulong)batchSize, 1, 1), new MTLSize(256, 1, 1));
        return true;
    }

    internal bool TryServingDecodeSwiGlu(IGpuBuffer input, IGpuBuffer output, int outerSize, int halfDim)
    {
        if (!ServingDecodeKernelsEnabled || _servingDecodeLibrary == IntPtr.Zero)
            return false;
        if (outerSize < 1 || outerSize > ServingDecodeGemvMaxM || halfDim <= 0 || (halfDim & 3) != 0)
            return false;

        var pipeline = GetPipeline("ServingDecode", _servingDecodeLibrary, "metal_swiglu_decode_vec4");
        int total4 = checked(outerSize * (halfDim >> 2));
        var (grid, tpg) = pipeline.Calculate1DDispatch(total4);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(input.Handle, 0, 0);
        enc.SetBuffer(output.Handle, 0, 1);
        enc.SetBytes(outerSize, 2);
        enc.SetBytes(halfDim, 3);
        enc.DispatchThreadgroups(grid, tpg);
        return true;
    }

    internal bool TryFusedSwiGluSplitDecode(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer output, int totalElements)
    {
        if (!IsAvailable || _servingDecodeLibrary == IntPtr.Zero || totalElements <= 0)
            return false;
        if (gate.Size < totalElements || up.Size < totalElements || output.Size < totalElements)
            throw new ArgumentException("Split SwiGLU decode buffers are smaller than totalElements.");

        var pipeline = GetPipeline("ServingDecode", _servingDecodeLibrary, "metal_swiglu_split_decode");
        var (grid, tpg) = pipeline.Calculate1DDispatch(totalElements);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(gate.Handle, 0, 0);
        enc.SetBuffer(up.Handle, 0, 1);
        enc.SetBuffer(output.Handle, 0, 2);
        enc.SetBytes(totalElements, 3);
        enc.DispatchThreadgroups(grid, tpg);
        return true;
    }
}
