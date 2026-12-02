// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

// The masked row logsumexp kernels, compiled with the knowledge-distillation module.
public sealed partial class HipBackend : ITailLogSumExpBackend
{
    unsafe bool ITailLogSumExpBackend.TryTailLogSumExpForward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null || mod.TailLogSumExpForward == IntPtr.Zero)
            return false;

        GpuBufferCapacity.Require(x, (long)rows * cols, nameof(x));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));
        GpuBufferCapacity.Require(tail, rows, nameof(tail));

        IntPtr pX = GetHipFusedBufferHandle(x, nameof(x));
        IntPtr pIdx = GetHipFusedBufferHandle(topIndices, nameof(topIndices));
        IntPtr pTail = GetHipFusedBufferHandle(tail, nameof(tail));
        int r = rows;
        int c = cols;
        int kk = k;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(TailLogSumExpKernels.WorkgroupSize);
        uint gridX = (uint)Math.Min(4096, Math.Max(1, rows));

        void** args = stackalloc void*[6];
        args[0] = &pX; args[1] = &pIdx; args[2] = &pTail;
        args[3] = &r; args[4] = &c; args[5] = &kk;
        LaunchKernel(mod.TailLogSumExpForward, gridX, blockX, args);
        return true;
    }

    unsafe bool ITailLogSumExpBackend.TryTailLogSumExpBackward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, IGpuBuffer gradTail, IGpuBuffer gradX, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null || mod.TailLogSumExpBackward == IntPtr.Zero)
            return false;

        GpuBufferCapacity.Require(x, (long)rows * cols, nameof(x));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));
        GpuBufferCapacity.Require(tail, rows, nameof(tail));
        GpuBufferCapacity.Require(gradTail, rows, nameof(gradTail));
        GpuBufferCapacity.Require(gradX, (long)rows * cols, nameof(gradX));

        IntPtr pX = GetHipFusedBufferHandle(x, nameof(x));
        IntPtr pIdx = GetHipFusedBufferHandle(topIndices, nameof(topIndices));
        IntPtr pTail = GetHipFusedBufferHandle(tail, nameof(tail));
        IntPtr pG = GetHipFusedBufferHandle(gradTail, nameof(gradTail));
        IntPtr pGx = GetHipFusedBufferHandle(gradX, nameof(gradX));
        int r = rows;
        int c = cols;
        int kk = k;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(TailLogSumExpKernels.WorkgroupSize);
        uint gridX = (uint)Math.Min(4096, Math.Max(1, rows));

        void** args = stackalloc void*[8];
        args[0] = &pX; args[1] = &pIdx; args[2] = &pTail; args[3] = &pG; args[4] = &pGx;
        args[5] = &r; args[6] = &c; args[7] = &kk;
        LaunchKernel(mod.TailLogSumExpBackward, gridX, blockX, args);
        return true;
    }
}
