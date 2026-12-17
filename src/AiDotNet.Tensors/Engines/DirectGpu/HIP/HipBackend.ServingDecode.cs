// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Internal serving / autoregressive decode HIP kernel dispatch (M <= 4 GEMV, S_q == 1 Flash-Decoding GQA,
// zero-allocation KV-cache slice scatter, fused Residual-RMSNorm, and vectorized SwiGLU decode).
using System;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

public sealed partial class HipBackend
{
    private IntPtr _servingDecodeModule;
    private long _servingDecodeGemvDispatchCount;
    private long _servingDecodeFlashAttentionDispatchCount;

    /// <summary>
    /// Enables or disables the specialized low-batch serving decode HIP kernels (<c>M &lt;= 4</c> GEMV,
    /// <c>S_q == 1</c> Flash-Decoding GQA, and vectorized decode SwiGLU). Defaults to true.
    /// </summary>
    internal bool ServingDecodeKernelsEnabled { get; set; } = true;

    internal long ServingDecodeGemvDispatchCount => Interlocked.Read(ref _servingDecodeGemvDispatchCount);
    internal long ServingDecodeFlashAttentionDispatchCount => Interlocked.Read(ref _servingDecodeFlashAttentionDispatchCount);

    private const int ServingDecodeGemvMaxM = 4;
    private const int ServingDecodeGemvMinK = 256;
    private const int ServingDecodeFlashDecodeMaxHeadDim = 256;
    private const int ServingDecodeFlashDecodeNumWarps = 8;

    private void CompileServingDecodeModule()
    {
        try
        {
            // Compile without fast-math so -INFINITY in Flash-Decoding online softmax is preserved.
            CompileKernelModule(
                HipServingDecodeKernels.GetSource(),
                "serving_decode",
                ref _servingDecodeModule,
                HipServingDecodeKernels.GetKernelNames(),
                useFastMath: false);
        }
        catch (OutOfMemoryException)
        {
            throw;
        }
        catch (Exception ex)
        {
            _servingDecodeModule = IntPtr.Zero;
            System.Diagnostics.Trace.TraceWarning($"HIP serving decode kernels are unavailable: {ex.Message}");
        }
    }

    private void DisposeServingDecodeModule()
    {
        if (_servingDecodeModule != IntPtr.Zero)
        {
            UnloadModule(_servingDecodeModule);
            _servingDecodeModule = IntPtr.Zero;
        }
    }

    internal unsafe bool TryServingDecodeGemv(
        IGpuBuffer A, IGpuBuffer B, IGpuBuffer C,
        int M, int N, int K, bool transB, float alpha, float beta)
    {
        if (!ServingDecodeKernelsEnabled || _servingDecodeModule == IntPtr.Zero)
            return false;
        if (M < 1 || M > ServingDecodeGemvMaxM || K < ServingDecodeGemvMinK || N <= 0)
            return false;
        if (!(alpha > 0f || alpha < 0f))
            return false;

        IntPtr aPtr = A.Handle;
        IntPtr bPtr = B.Handle;
        IntPtr cPtr = C.Handle;
        int m = M, n = N, k = K;
        float al = alpha, be = beta;

        if (transB)
        {
            if (!_kernelCache.TryGetValue("hip_gemv_m1_nt", out var ntKernel))
                return false;
            void** args = stackalloc void*[8];
            args[0] = &aPtr; args[1] = &bPtr; args[2] = &cPtr;
            args[3] = &m; args[4] = &n; args[5] = &k;
            args[6] = &al; args[7] = &be;
            uint gridX = (uint)(((long)N + 3) / 4);
            LaunchKernel(ntKernel, gridX, 128, args);
            HipNativeBindings.CheckError(HipNativeBindings.hipStreamSynchronize(_stream), "hipStreamSynchronize");
            Interlocked.Increment(ref _servingDecodeGemvDispatchCount);
            return true;
        }

        bool vec4Ok = (N & 3) == 0 && (((bPtr.ToInt64() | cPtr.ToInt64()) & 15) == 0);
        string nnKernelName = vec4Ok ? "hip_gemv_m1_nn_vec4" : "hip_gemv_m1_nn";
        if (!_kernelCache.TryGetValue(nnKernelName, out var nnKernel))
        {
            if (vec4Ok && _kernelCache.TryGetValue("hip_gemv_m1_nn", out nnKernel))
                vec4Ok = false;
            else
                return false;
        }

        void** nnArgs = stackalloc void*[8];
        nnArgs[0] = &aPtr; nnArgs[1] = &bPtr; nnArgs[2] = &cPtr;
        nnArgs[3] = &m; nnArgs[4] = &n; nnArgs[5] = &k;
        nnArgs[6] = &al; nnArgs[7] = &be;
        long colsPerBlock = vec4Ok ? 128 : 32;
        uint nnGridX = (uint)(((long)N + colsPerBlock - 1) / colsPerBlock);
        LaunchKernel2D(nnKernel, nnGridX, 1, 32, 8, nnArgs);
        HipNativeBindings.CheckError(HipNativeBindings.hipStreamSynchronize(_stream), "hipStreamSynchronize");
        Interlocked.Increment(ref _servingDecodeGemvDispatchCount);
        return true;
    }

    internal unsafe bool TryFlashDecodeGqa(
        IGpuBuffer query, IGpuBuffer key, IGpuBuffer value, IGpuBuffer output,
        int batch, int numHeads, int numKVHeads, int seqK, int headDim, float scale, float softcap)
    {
        if (!ServingDecodeKernelsEnabled || _servingDecodeModule == IntPtr.Zero)
            return false;
        if (batch <= 0 || numHeads <= 0 || numKVHeads <= 0 || seqK <= 0
            || headDim <= 0 || headDim > ServingDecodeFlashDecodeMaxHeadDim
            || (numHeads % numKVHeads) != 0)
            return false;

        long totalHeads = (long)batch * numHeads;
        if (totalHeads > int.MaxValue)
            return false;

        if (!_kernelCache.TryGetValue("hip_flash_decode_gqa", out var kernel))
            return false;

        IntPtr qPtr = query.Handle;
        IntPtr kPtr = key.Handle;
        IntPtr vPtr = value.Handle;
        IntPtr oPtr = output.Handle;
        int b = batch, nh = numHeads, nkv = numKVHeads, sk = seqK, hd = headDim;
        float sc = scale, cap = softcap;

        void** args = stackalloc void*[11];
        args[0] = &qPtr; args[1] = &kPtr; args[2] = &vPtr; args[3] = &oPtr;
        args[4] = &b; args[5] = &nh; args[6] = &nkv; args[7] = &sk;
        args[8] = &hd; args[9] = &sc; args[10] = &cap;

        uint sharedBytes = (uint)((2 * ServingDecodeFlashDecodeNumWarps
            + ServingDecodeFlashDecodeNumWarps * headDim) * sizeof(float));
        LaunchKernelWithSharedMem(kernel, (uint)totalHeads, 256, sharedBytes, args);
        Synchronize();
        Interlocked.Increment(ref _servingDecodeFlashAttentionDispatchCount);
        return true;
    }

    internal unsafe bool TryKvCacheScatterPair(
        IGpuBuffer kNew, IGpuBuffer vNew, IGpuBuffer kCache, IGpuBuffer vCache,
        int batch, int numKVHeads, int maxSeqLen, int seqNew, int headDim, int pos)
    {
        if (!ServingDecodeKernelsEnabled || !IsAvailable || _servingDecodeModule == IntPtr.Zero)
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

        if (!_kernelCache.TryGetValue("hip_kv_cache_scatter_pair", out var kernel))
            return false;

        IntPtr knPtr = kNew.Handle;
        IntPtr vnPtr = vNew.Handle;
        IntPtr kcPtr = kCache.Handle;
        IntPtr vcPtr = vCache.Handle;
        int b = batch, nkv = numKVHeads, maxS = maxSeqLen, sn = seqNew, hd = headDim, p = pos;

        void** args = stackalloc void*[10];
        args[0] = &knPtr; args[1] = &vnPtr; args[2] = &kcPtr; args[3] = &vcPtr;
        args[4] = &b; args[5] = &nkv; args[6] = &maxS; args[7] = &sn; args[8] = &hd; args[9] = &p;

        bool vec4Ok = (headDim & 3) == 0
            && (((knPtr.ToInt64() | vnPtr.ToInt64() | kcPtr.ToInt64() | vcPtr.ToInt64()) & 15) == 0);
        long workItems = vec4Ok ? (srcElements >> 2) : srcElements;
        uint gridX = (uint)((workItems + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(kernel, gridX, (uint)DefaultBlockSize, args);
        return true;
    }

    internal unsafe bool TryFusedResidualRmsNorm(
        IGpuBuffer residual, IGpuBuffer x, IGpuBuffer gamma,
        IGpuBuffer residualOut, IGpuBuffer normOut, IGpuBuffer? saveRms,
        int batchSize, int normalizedSize, float epsilon)
    {
        if (!ServingDecodeKernelsEnabled || !IsAvailable || _servingDecodeModule == IntPtr.Zero)
            return false;
        if (batchSize <= 0 || normalizedSize <= 0)
            return false;

        long elements = (long)batchSize * normalizedSize;
        if (residual.Size < elements || x.Size < elements || residualOut.Size < elements
            || normOut.Size < elements || gamma.Size < normalizedSize
            || (saveRms is not null && saveRms.Size < batchSize))
            throw new ArgumentException("Fused residual RMSNorm buffers are smaller than the requested extents.");

        if (!_kernelCache.TryGetValue("hip_fused_residual_rmsnorm", out var kernel))
            return false;

        IntPtr rPtr = residual.Handle;
        IntPtr xPtr = x.Handle;
        IntPtr gPtr = gamma.Handle;
        IntPtr roPtr = residualOut.Handle;
        IntPtr noPtr = normOut.Handle;
        IntPtr sPtr = saveRms?.Handle ?? IntPtr.Zero;
        int bs = batchSize, ns = normalizedSize;
        float eps = epsilon;

        void** args = stackalloc void*[9];
        args[0] = &rPtr; args[1] = &xPtr; args[2] = &gPtr;
        args[3] = &roPtr; args[4] = &noPtr; args[5] = &sPtr;
        args[6] = &bs; args[7] = &ns; args[8] = &eps;

        LaunchKernel(kernel, (uint)batchSize, (uint)DefaultBlockSize, args);
        return true;
    }

    internal unsafe bool TryServingDecodeSwiGlu(IGpuBuffer input, IGpuBuffer output, int outerSize, int halfDim)
    {
        if (!ServingDecodeKernelsEnabled || _servingDecodeModule == IntPtr.Zero)
            return false;
        if (outerSize < 1 || outerSize > ServingDecodeGemvMaxM || halfDim <= 0 || (halfDim & 3) != 0)
            return false;

        IntPtr inPtr = input.Handle;
        IntPtr outPtr = output.Handle;
        if (((inPtr.ToInt64() | outPtr.ToInt64()) & 15) != 0)
            return false;
        if (!_kernelCache.TryGetValue("hip_swiglu_decode_vec4", out var kernel))
            return false;

        int outer = outerSize, half = halfDim;
        void** args = stackalloc void*[4];
        args[0] = &inPtr; args[1] = &outPtr; args[2] = &outer; args[3] = &half;

        long total4 = (long)outerSize * (halfDim >> 2);
        uint gridX = (uint)((total4 + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(kernel, gridX, (uint)DefaultBlockSize, args);
        return true;
    }

    internal unsafe bool TryFusedSwiGluSplitDecode(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer output, int totalElements)
    {
        if (!ServingDecodeKernelsEnabled || !IsAvailable || _servingDecodeModule == IntPtr.Zero || totalElements <= 0)
            return false;
        if (gate.Size < totalElements || up.Size < totalElements || output.Size < totalElements)
            throw new ArgumentException("Split SwiGLU decode buffers are smaller than totalElements.");
        if (!_kernelCache.TryGetValue("hip_swiglu_split_decode", out var kernel))
            return false;

        IntPtr gPtr = gate.Handle;
        IntPtr uPtr = up.Handle;
        IntPtr oPtr = output.Handle;
        int n = totalElements;
        void** args = stackalloc void*[4];
        args[0] = &gPtr; args[1] = &uPtr; args[2] = &oPtr; args[3] = &n;

        bool vec4Ok = (totalElements & 3) == 0
            && (((gPtr.ToInt64() | uPtr.ToInt64() | oPtr.ToInt64()) & 15) == 0);
        long workItems = vec4Ok ? (totalElements >> 2) : totalElements;
        uint gridX = (uint)((workItems + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(kernel, gridX, (uint)DefaultBlockSize, args);
        return true;
    }
}
