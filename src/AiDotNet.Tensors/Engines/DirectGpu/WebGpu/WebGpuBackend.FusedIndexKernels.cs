#if NET7_0_OR_GREATER
// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

// Native WebGPU WGSL class-gather/scatter and float-ID embedding kernels (WebGpuGeneralLossAndIndexKernels),
// falling back to PortableFusedIndexKernels only when pipeline compilation is unavailable.
public sealed partial class WebGpuBackend : IFusedIndexKernels
{
    bool IFusedIndexKernels.HasClassGatherKernels => GeneralLossAndIndexReady;

    bool IFusedIndexKernels.HasFloatIdEmbeddingKernels => GeneralLossAndIndexReady;

    bool IFusedIndexKernels.HasWhereSelectKernel => true;

    void IFusedIndexKernels.GatherClassValues(IGpuBuffer values, IGpuBuffer classIndices, IGpuBuffer output, int rows, int numClasses)
    {
        if (rows <= 0) return;
        if (!GeneralLossAndIndexReady || (long)rows * numClasses > uint.MaxValue)
        {
            PortableFusedIndexKernels.GatherClassValues(this, values, classIndices, output, rows, numClasses);
            return;
        }
        DispatchWebGpuGeneralGroups("gather_class_values", WebGpuGeneralGroups1D(rows),
            new[] { values, classIndices, output }, rows, numClasses);
    }

    void IFusedIndexKernels.ScatterClassGrad(IGpuBuffer gradOutput, IGpuBuffer classIndices, IGpuBuffer grad, int rows, int numClasses)
    {
        long total = (long)rows * numClasses;
        if (total <= 0) return;
        if (!GeneralLossAndIndexReady || total > uint.MaxValue)
        {
            PortableFusedIndexKernels.ScatterClassGrad(this, gradOutput, classIndices, grad, rows, numClasses);
            return;
        }
        DispatchWebGpuGeneralGroups("scatter_class_grad", WebGpuGeneralGroups1D(total),
            new[] { gradOutput, classIndices, grad }, rows, numClasses);
    }

    void IFusedIndexKernels.EmbeddingFromFloatIds(IGpuBuffer ids, IGpuBuffer table, IGpuBuffer output, int numIndices, int embeddingDim, int vocabSize)
    {
        long total = (long)numIndices * embeddingDim;
        if (total <= 0) return;
        if (!GeneralLossAndIndexReady || total > uint.MaxValue || (long)vocabSize * embeddingDim > uint.MaxValue)
        {
            PortableFusedIndexKernels.EmbeddingFromFloatIds(this, ids, table, output, numIndices, embeddingDim, vocabSize);
            return;
        }
        DispatchWebGpuGeneralGroups("embedding_forward_float_ids", WebGpuGeneralGroups1D(total),
            new[] { ids, table, output }, numIndices, embeddingDim, vocabSize);
    }

    void IFusedIndexKernels.EmbeddingBackwardFromFloatIds(IGpuBuffer gradOutput, IGpuBuffer ids, IGpuBuffer gradTable, int numIndices, int embeddingDim, int vocabSize)
    {
        long total = (long)numIndices * embeddingDim;
        if (total <= 0 || vocabSize <= 0) return;
        if (!GeneralLossAndIndexReady || total > uint.MaxValue || (long)vocabSize * embeddingDim > uint.MaxValue)
        {
            PortableFusedIndexKernels.EmbeddingBackwardFromFloatIds(this, gradOutput, ids, gradTable, numIndices, embeddingDim, vocabSize);
            return;
        }
        DispatchWebGpuGeneralGroups("embedding_backward_float_ids", WebGpuGeneralGroups1D(total),
            new[] { gradOutput, ids, gradTable }, numIndices, embeddingDim, vocabSize);
    }

    void IFusedIndexKernels.EmbeddingBackwardFromFloatIdsDeterministic(IGpuBuffer gradOutput, IGpuBuffer ids, IGpuBuffer links, IGpuBuffer gradTable, int numIndices, int embeddingDim, int vocabSize)
    {
        long total = (long)numIndices * embeddingDim;
        if (total <= 0 || vocabSize <= 0) return;
        if (!GeneralLossAndIndexReady || total > uint.MaxValue || (long)vocabSize * embeddingDim > uint.MaxValue)
        {
            PortableFusedIndexKernels.EmbeddingBackwardFromFloatIds(this, gradOutput, ids, gradTable, numIndices, embeddingDim, vocabSize);
            return;
        }
        // Bitonic sort of positions by (id, position) into links[2N, 2N + P), then the links and the ordered sums:
        // every stage is recorded in one pass and submitted once (each (j, k) step keeps its own uniforms), so the
        // sort's ~log^2(P)/2 dependent steps cost GPU ordering only, not a host wait each.
        int sortSize = FloatIdEmbeddingLinks.SortSize(numIndices);
        var stages = new System.Collections.Generic.List<WebGpuGeneralStage>
        {
            new("embedding_float_ids_sort_init", WebGpuGeneralGroups1D(sortSize), new[] { links }, numIndices, sortSize),
        };
        for (int k = 2; k <= sortSize; k <<= 1)
            for (int j = k >> 1; j > 0; j >>= 1)
                stages.Add(new("embedding_float_ids_sort_step", WebGpuGeneralGroups1D(sortSize),
                    new[] { ids, links }, numIndices, sortSize, j, k));
        stages.Add(new("embedding_float_ids_links_from_sorted", WebGpuGeneralGroups1D(numIndices),
            new[] { ids, links }, numIndices));
        stages.Add(new("embedding_backward_float_ids_det", WebGpuGeneralGroups1D(total),
            new[] { gradOutput, ids, links, gradTable }, numIndices, embeddingDim, vocabSize));
        DispatchWebGpuGeneralChain(stages);
    }
}
#endif
