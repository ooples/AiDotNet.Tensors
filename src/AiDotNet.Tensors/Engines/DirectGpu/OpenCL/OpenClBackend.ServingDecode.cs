// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Internal serving / autoregressive decode OpenCL kernel dispatch (M <= 4 GEMV, S_q == 1 Flash-Decoding GQA,
// zero-allocation KV-cache slice scatter, fused Residual-RMSNorm, and vectorized SwiGLU decode).
using System;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

public sealed partial class OpenClBackend
{
    private bool _servingDecodeLoaded;
    private long _servingDecodeGemvDispatchCount;
    private long _servingDecodeFlashAttentionDispatchCount;

    internal bool ServingDecodeKernelsEnabled { get; set; } = true;
    internal long ServingDecodeGemvDispatchCount => Interlocked.Read(ref _servingDecodeGemvDispatchCount);
    internal long ServingDecodeFlashAttentionDispatchCount => Interlocked.Read(ref _servingDecodeFlashAttentionDispatchCount);

    private const int ServingDecodeGemvMaxM = 4;
    private const int ServingDecodeGemvMinK = 256;
    private const int ServingDecodeFlashDecodeMaxHeadDim = 256;

    private void CompileServingDecodeKernels()
    {
        if (_context is null)
            return;
        try
        {
            var program = CompileOrLoadCached(
                OpenClServingDecodeKernels.GetSource(),
                OpenClBuildOptions.SafeMathFlags,
                "Serving decode kernels");
            _programs.Add(program);
            foreach (var name in OpenClServingDecodeKernels.GetKernelNames())
            {
                _kernelCache[name] = new DirectOpenClKernel(_context, program, name);
            }
            _servingDecodeLoaded = true;
        }
        catch (OutOfMemoryException)
        {
            throw;
        }
        catch (Exception ex)
        {
            _servingDecodeLoaded = false;
            WriteDiag($"[OpenClBackend] Serving decode kernels unavailable: {ex.Message}");
        }
    }

    private bool FitsFixedWorkGroup(DirectOpenClKernel kernel, int localX, int localY = 1)
    {
        ulong total = (ulong)localX * (ulong)localY;
        if (total > kernel.MaxWorkGroupSize)
            return false;
        if (_maxWorkGroupSize > 0 && total > _maxWorkGroupSize)
            return false;
        if (_maxWorkItemSizes.Length > 0 && (ulong)localX > _maxWorkItemSizes[0])
            return false;
        if (localY > 1 && (_maxWorkItemSizes.Length < 2 || (ulong)localY > _maxWorkItemSizes[1]))
            return false;
        return true;
    }

    internal bool TryServingDecodeGemv(
        IGpuBuffer A, IGpuBuffer B, IGpuBuffer C,
        int M, int N, int K, bool transB, float alpha, float beta)
    {
        if (_context is null || !ServingDecodeKernelsEnabled || !_servingDecodeLoaded)
            return false;
        if (M < 1 || M > ServingDecodeGemvMaxM || K < ServingDecodeGemvMinK || N <= 0)
            return false;
        if (!(alpha > 0f || alpha < 0f))
            return false;

        if (transB)
        {
            if (!_kernelCache.TryGetValue("ocl_gemv_m1_nt", out var ntKernel)
                || !FitsFixedWorkGroup(ntKernel, 128))
                return false;
            ntKernel.SetArg(0, A.Handle);
            ntKernel.SetArg(1, B.Handle);
            ntKernel.SetArg(2, C.Handle);
            ntKernel.SetArg(3, M);
            ntKernel.SetArg(4, N);
            ntKernel.SetArg(5, K);
            ntKernel.SetArg(6, alpha);
            ntKernel.SetArg(7, beta);

            int groups = (int)(((long)N + 3) / 4);
            ntKernel.Execute1D(checked(groups * 128), 128);
            Interlocked.Increment(ref _servingDecodeGemvDispatchCount);
            return true;
        }

        if (!_kernelCache.TryGetValue("ocl_gemv_m1_nn", out var nnKernel)
            || !FitsFixedWorkGroup(nnKernel, 32, 8))
            return false;
        nnKernel.SetArg(0, A.Handle);
        nnKernel.SetArg(1, B.Handle);
        nnKernel.SetArg(2, C.Handle);
        nnKernel.SetArg(3, M);
        nnKernel.SetArg(4, N);
        nnKernel.SetArg(5, K);
        nnKernel.SetArg(6, alpha);
        nnKernel.SetArg(7, beta);

        int groupsX = (int)(((long)N + 31) / 32);
        nnKernel.Execute2D(checked(groupsX * 32), 8, 32, 8);
        Interlocked.Increment(ref _servingDecodeGemvDispatchCount);
        return true;
    }

    internal bool TryFlashDecodeGqa(
        IGpuBuffer query, IGpuBuffer key, IGpuBuffer value, IGpuBuffer output,
        int batch, int numHeads, int numKVHeads, int seqK, int headDim, float scale, float softcap)
    {
        if (_context is null || !ServingDecodeKernelsEnabled || !_servingDecodeLoaded)
            return false;
        if (batch <= 0 || numHeads <= 0 || numKVHeads <= 0 || seqK <= 0
            || headDim <= 0 || headDim > ServingDecodeFlashDecodeMaxHeadDim
            || (numHeads % numKVHeads) != 0)
            return false;

        long totalHeads = (long)batch * numHeads;
        if (totalHeads * 256 > int.MaxValue)
            return false;

        if (!_kernelCache.TryGetValue("ocl_flash_decode_gqa", out var kernel)
            || !FitsFixedWorkGroup(kernel, 256))
            return false;

        kernel.SetArg(0, query.Handle);
        kernel.SetArg(1, key.Handle);
        kernel.SetArg(2, value.Handle);
        kernel.SetArg(3, output.Handle);
        kernel.SetArg(4, batch);
        kernel.SetArg(5, numHeads);
        kernel.SetArg(6, numKVHeads);
        kernel.SetArg(7, seqK);
        kernel.SetArg(8, headDim);
        kernel.SetArg(9, scale);
        kernel.SetArg(10, softcap);

        kernel.Execute1D((int)(totalHeads * 256), 256);
        Interlocked.Increment(ref _servingDecodeFlashAttentionDispatchCount);
        return true;
    }

    internal bool TryKvCacheScatterPair(
        IGpuBuffer kNew, IGpuBuffer vNew, IGpuBuffer kCache, IGpuBuffer vCache,
        int batch, int numKVHeads, int maxSeqLen, int seqNew, int headDim, int pos)
    {
        if (_context is null || !ServingDecodeKernelsEnabled || !IsAvailable || !_servingDecodeLoaded)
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

        if (!_kernelCache.TryGetValue("ocl_kv_cache_scatter_pair", out var kernel))
            return false;

        kernel.SetArg(0, kNew.Handle);
        kernel.SetArg(1, vNew.Handle);
        kernel.SetArg(2, kCache.Handle);
        kernel.SetArg(3, vCache.Handle);
        kernel.SetArg(4, batch);
        kernel.SetArg(5, numKVHeads);
        kernel.SetArg(6, maxSeqLen);
        kernel.SetArg(7, seqNew);
        kernel.SetArg(8, headDim);
        kernel.SetArg(9, pos);

        int local = CalculateOptimalWorkGroupSize1D((int)srcElements);
        int global = (int)(((srcElements + local - 1) / local) * local);
        kernel.Execute1D(global, local);
        return true;
    }

    internal bool TryFusedResidualRmsNorm(
        IGpuBuffer residual, IGpuBuffer x, IGpuBuffer gamma,
        IGpuBuffer residualOut, IGpuBuffer normOut, IGpuBuffer? saveRms,
        int batchSize, int normalizedSize, float epsilon)
    {
        if (_context is null || !ServingDecodeKernelsEnabled || !IsAvailable || !_servingDecodeLoaded)
            return false;
        if (batchSize <= 0 || normalizedSize <= 0)
            return false;

        long elements = (long)batchSize * normalizedSize;
        if (residual.Size < elements || x.Size < elements || residualOut.Size < elements
            || normOut.Size < elements || gamma.Size < normalizedSize
            || (saveRms is not null && saveRms.Size < batchSize))
            throw new ArgumentException("Fused residual RMSNorm buffers are smaller than the requested extents.");

        if (!_kernelCache.TryGetValue("ocl_fused_residual_rmsnorm", out var kernel)
            || !FitsFixedWorkGroup(kernel, 256))
            return false;

        kernel.SetArg(0, residual.Handle);
        kernel.SetArg(1, x.Handle);
        kernel.SetArg(2, gamma.Handle);
        kernel.SetArg(3, residualOut.Handle);
        kernel.SetArg(4, normOut.Handle);
        kernel.SetArg(5, saveRms is not null ? saveRms.Handle : normOut.Handle);
        kernel.SetArg(6, saveRms is not null ? 1 : 0);
        kernel.SetArg(7, batchSize);
        kernel.SetArg(8, normalizedSize);
        kernel.SetArg(9, epsilon);

        kernel.Execute1D(checked(batchSize * 256), 256);
        return true;
    }

    internal bool TryServingDecodeSwiGlu(IGpuBuffer input, IGpuBuffer output, int outerSize, int halfDim)
    {
        if (_context is null || !ServingDecodeKernelsEnabled || !_servingDecodeLoaded)
            return false;
        if (outerSize < 1 || outerSize > ServingDecodeGemvMaxM || halfDim <= 0 || (halfDim & 3) != 0)
            return false;
        if (!_kernelCache.TryGetValue("ocl_swiglu_decode_vec4", out var kernel))
            return false;

        kernel.SetArg(0, input.Handle);
        kernel.SetArg(1, output.Handle);
        kernel.SetArg(2, outerSize);
        kernel.SetArg(3, halfDim);

        int total4 = checked(outerSize * (halfDim >> 2));
        int local = CalculateOptimalWorkGroupSize1D(total4);
        int global = ((total4 + local - 1) / local) * local;
        kernel.Execute1D(global, local);
        return true;
    }

    internal bool TryFusedSwiGluSplitDecode(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer output, int totalElements)
    {
        if (_context is null || !ServingDecodeKernelsEnabled || !IsAvailable || !_servingDecodeLoaded || totalElements <= 0)
            return false;
        if (gate.Size < totalElements || up.Size < totalElements || output.Size < totalElements)
            throw new ArgumentException("Split SwiGLU decode buffers are smaller than totalElements.");
        if (!_kernelCache.TryGetValue("ocl_swiglu_split_decode", out var kernel))
            return false;

        kernel.SetArg(0, gate.Handle);
        kernel.SetArg(1, up.Handle);
        kernel.SetArg(2, output.Handle);
        kernel.SetArg(3, totalElements);

        int local = CalculateOptimalWorkGroupSize1D(totalElements);
        int global = ((totalElements + local - 1) / local) * local;
        kernel.Execute1D(global, local);
        return true;
    }
}
