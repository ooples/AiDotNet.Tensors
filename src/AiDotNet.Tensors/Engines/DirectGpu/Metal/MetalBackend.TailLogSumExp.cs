// Copyright (c) CrowdTrainer LLC. All rights reserved.

using static AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalNativeBindings;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

// The masked row logsumexp kernels, in the knowledge-distillation library.
public sealed partial class MetalBackend : ITailLogSumExpBackend
{
    bool ITailLogSumExpBackend.TryTailLogSumExpForward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, int rows, int cols, int k)
    {
        if (!IsAvailable || rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;

        GpuBufferCapacity.Require(x, (long)rows * cols, nameof(x));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));
        GpuBufferCapacity.Require(tail, rows, nameof(tail));

        var mbX = AsMetalGeneratedBuffer(x, nameof(x));
        var mbIdx = AsMetalGeneratedBuffer(topIndices, nameof(topIndices));
        var mbTail = AsMetalGeneratedBuffer(tail, nameof(tail));
        var pipe = GetKnowledgeDistillationPipeline("tail_logsumexp_fwd_f32");
        if (!TrySelectRowReductionGroupSize(pipe, out int groupSize))
            return false;

        ulong groups = ComputeMetalKdThreadgroups(rows);
        using var encoder = new MetalKdEncoderScope(_commandQueue);
        encoder.SetPipelineState(pipe.Handle);
        encoder.SetBuffer(mbX, 0);
        encoder.SetBuffer(mbIdx, 1);
        encoder.SetBuffer(mbTail, 2);
        encoder.SetBytes(rows, 3);
        encoder.SetBytes(cols, 4);
        encoder.SetBytes(k, 5);
        encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
        encoder.Complete();
        return true;
    }

    bool ITailLogSumExpBackend.TryTailLogSumExpBackward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, IGpuBuffer gradTail, IGpuBuffer gradX, int rows, int cols, int k)
    {
        if (!IsAvailable || rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;

        GpuBufferCapacity.Require(x, (long)rows * cols, nameof(x));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));
        GpuBufferCapacity.Require(tail, rows, nameof(tail));
        GpuBufferCapacity.Require(gradTail, rows, nameof(gradTail));
        GpuBufferCapacity.Require(gradX, (long)rows * cols, nameof(gradX));

        var mbX = AsMetalGeneratedBuffer(x, nameof(x));
        var mbIdx = AsMetalGeneratedBuffer(topIndices, nameof(topIndices));
        var mbTail = AsMetalGeneratedBuffer(tail, nameof(tail));
        var mbG = AsMetalGeneratedBuffer(gradTail, nameof(gradTail));
        var mbGx = AsMetalGeneratedBuffer(gradX, nameof(gradX));
        var pipe = GetKnowledgeDistillationPipeline("tail_logsumexp_bwd_f32");
        if (!TrySelectRowReductionGroupSize(pipe, out int groupSize))
            return false;

        ulong groups = ComputeMetalKdThreadgroups(rows);
        using var encoder = new MetalKdEncoderScope(_commandQueue);
        encoder.SetPipelineState(pipe.Handle);
        encoder.SetBuffer(mbX, 0);
        encoder.SetBuffer(mbIdx, 1);
        encoder.SetBuffer(mbTail, 2);
        encoder.SetBuffer(mbG, 3);
        encoder.SetBuffer(mbGx, 4);
        encoder.SetBytes(rows, 5);
        encoder.SetBytes(cols, 6);
        encoder.SetBytes(k, 7);
        encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
        encoder.Complete();
        return true;
    }
}
