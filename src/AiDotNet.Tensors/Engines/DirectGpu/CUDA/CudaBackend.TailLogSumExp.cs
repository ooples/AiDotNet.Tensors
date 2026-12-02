// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

// The masked row logsumexp kernels, compiled with the knowledge-distillation module.
public sealed partial class CudaBackend : ITailLogSumExpBackend
{
    unsafe bool ITailLogSumExpBackend.TryTailLogSumExpForward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;
        if (!EnsureKnowledgeDistillationKernelsLoaded()
            || !_kernelCache.TryGetValue("tail_logsumexp_fwd_f32", out IntPtr kernel))
        {
            return false;
        }

        GpuBufferCapacity.Require(x, (long)rows * cols, nameof(x));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));
        GpuBufferCapacity.Require(tail, rows, nameof(tail));

        IntPtr pX = x.Handle;
        IntPtr pIdx = topIndices.Handle;
        IntPtr pTail = tail.Handle;
        int r = rows;
        int c = cols;
        int kk = k;
        uint gridX = ComputeCudaKdRowBlocks(rows);

        void** args = stackalloc void*[6];
        args[0] = &pX;
        args[1] = &pIdx;
        args[2] = &pTail;
        args[3] = &r;
        args[4] = &c;
        args[5] = &kk;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, gridX, 1, 1, (uint)TailLogSumExpKernels.WorkgroupSize, 1, 1, args, 0);
            }
        }
        return true;
    }

    unsafe bool ITailLogSumExpBackend.TryTailLogSumExpBackward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, IGpuBuffer gradTail, IGpuBuffer gradX, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;
        if (!EnsureKnowledgeDistillationKernelsLoaded()
            || !_kernelCache.TryGetValue("tail_logsumexp_bwd_f32", out IntPtr kernel))
        {
            return false;
        }

        GpuBufferCapacity.Require(x, (long)rows * cols, nameof(x));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));
        GpuBufferCapacity.Require(tail, rows, nameof(tail));
        GpuBufferCapacity.Require(gradTail, rows, nameof(gradTail));
        GpuBufferCapacity.Require(gradX, (long)rows * cols, nameof(gradX));

        IntPtr pX = x.Handle;
        IntPtr pIdx = topIndices.Handle;
        IntPtr pTail = tail.Handle;
        IntPtr pG = gradTail.Handle;
        IntPtr pGx = gradX.Handle;
        int r = rows;
        int c = cols;
        int kk = k;
        uint gridX = ComputeCudaKdRowBlocks(rows);

        void** args = stackalloc void*[8];
        args[0] = &pX;
        args[1] = &pIdx;
        args[2] = &pTail;
        args[3] = &pG;
        args[4] = &pGx;
        args[5] = &r;
        args[6] = &c;
        args[7] = &kk;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, gridX, 1, 1, (uint)TailLogSumExpKernels.WorkgroupSize, 1, 1, args, 0);
            }
        }
        return true;
    }
}
