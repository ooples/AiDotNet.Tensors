// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

// The masked row logsumexp kernels, built with the knowledge-distillation program.
public sealed partial class OpenClBackend : ITailLogSumExpBackend
{
    bool ITailLogSumExpBackend.TryTailLogSumExpForward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || mod.TailLogSumExpForward is not { } kern || !kern.FitsDeviceLocalMemory)
            return false;

        GpuBufferCapacity.Require(x, (long)rows * cols, nameof(x));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));
        GpuBufferCapacity.Require(tail, rows, nameof(tail));

        int localSize = SelectOpenClRowReductionLocalSize(kern, TailLogSumExpKernels.WorkgroupSize);
        int globalSize = ComputeOpenClKdRowGlobalSize(rows, localSize);
        uint arg = 0;
        kern.SetArg(arg++, GetOpenClFusedBufferHandle(context, x, nameof(x)));
        kern.SetArg(arg++, GetOpenClFusedBufferHandle(context, topIndices, nameof(topIndices)));
        kern.SetArg(arg++, GetOpenClFusedBufferHandle(context, tail, nameof(tail)));
        kern.SetArg(arg++, rows);
        kern.SetArg(arg++, cols);
        kern.SetArg(arg, k);
        kern.Execute1D(globalSize, localSize);
        return true;
    }

    bool ITailLogSumExpBackend.TryTailLogSumExpBackward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, IGpuBuffer gradTail, IGpuBuffer gradX, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || mod.TailLogSumExpBackward is not { } kern || !kern.FitsDeviceLocalMemory)
            return false;

        GpuBufferCapacity.Require(x, (long)rows * cols, nameof(x));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));
        GpuBufferCapacity.Require(tail, rows, nameof(tail));
        GpuBufferCapacity.Require(gradTail, rows, nameof(gradTail));
        GpuBufferCapacity.Require(gradX, (long)rows * cols, nameof(gradX));

        int localSize = SelectOpenClRowReductionLocalSize(kern, TailLogSumExpKernels.WorkgroupSize);
        int globalSize = ComputeOpenClKdRowGlobalSize(rows, localSize);
        uint arg = 0;
        kern.SetArg(arg++, GetOpenClFusedBufferHandle(context, x, nameof(x)));
        kern.SetArg(arg++, GetOpenClFusedBufferHandle(context, topIndices, nameof(topIndices)));
        kern.SetArg(arg++, GetOpenClFusedBufferHandle(context, tail, nameof(tail)));
        kern.SetArg(arg++, GetOpenClFusedBufferHandle(context, gradTail, nameof(gradTail)));
        kern.SetArg(arg++, GetOpenClFusedBufferHandle(context, gradX, nameof(gradX)));
        kern.SetArg(arg++, rows);
        kern.SetArg(arg++, cols);
        kern.SetArg(arg, k);
        kern.Execute1D(globalSize, localSize);
        return true;
    }
}
