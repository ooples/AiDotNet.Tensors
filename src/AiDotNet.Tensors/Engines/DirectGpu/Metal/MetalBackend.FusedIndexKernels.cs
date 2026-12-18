// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

// Native Metal class-gather/scatter and float-ID embedding kernels (MetalGeneralLossAndIndexKernels),
// falling back to PortableFusedIndexKernels only when the library fails to compile.
public sealed partial class MetalBackend : IFusedIndexKernels
{
    bool IFusedIndexKernels.HasClassGatherKernels => GeneralLossAndIndexReady;

    bool IFusedIndexKernels.HasFloatIdEmbeddingKernels => GeneralLossAndIndexReady;

    bool IFusedIndexKernels.HasWhereSelectKernel => true;

    void IFusedIndexKernels.GatherClassValues(IGpuBuffer values, IGpuBuffer classIndices, IGpuBuffer output, int rows, int numClasses)
    {
        if (rows <= 0) return;
        if (!GeneralLossAndIndexReady)
        {
            PortableFusedIndexKernels.GatherClassValues(this, values, classIndices, output, rows, numClasses);
            return;
        }
        DispatchGeneralLossAndIndex("gather_class_values", GeneralOpsGroups1D(rows),
            new[] { values, classIndices, output }, new[] { rows, numClasses });
    }

    void IFusedIndexKernels.ScatterClassGrad(IGpuBuffer gradOutput, IGpuBuffer classIndices, IGpuBuffer grad, int rows, int numClasses)
    {
        long total = (long)rows * numClasses;
        if (total <= 0) return;
        if (!GeneralLossAndIndexReady)
        {
            PortableFusedIndexKernels.ScatterClassGrad(this, gradOutput, classIndices, grad, rows, numClasses);
            return;
        }
        DispatchGeneralLossAndIndex("scatter_class_grad", GeneralOpsGroups1D(total),
            new[] { gradOutput, classIndices, grad }, new[] { rows, numClasses });
    }

    void IFusedIndexKernels.EmbeddingFromFloatIds(IGpuBuffer ids, IGpuBuffer table, IGpuBuffer output, int numIndices, int embeddingDim, int vocabSize)
    {
        long total = (long)numIndices * embeddingDim;
        if (total <= 0) return;
        if (!GeneralLossAndIndexReady)
        {
            PortableFusedIndexKernels.EmbeddingFromFloatIds(this, ids, table, output, numIndices, embeddingDim, vocabSize);
            return;
        }
        DispatchGeneralLossAndIndex("embedding_forward_float_ids", GeneralOpsGroups1D(total),
            new[] { ids, table, output }, new[] { numIndices, embeddingDim, vocabSize });
    }

    void IFusedIndexKernels.EmbeddingBackwardFromFloatIds(IGpuBuffer gradOutput, IGpuBuffer ids, IGpuBuffer gradTable, int numIndices, int embeddingDim, int vocabSize)
    {
        long total = (long)numIndices * embeddingDim;
        if (total <= 0 || vocabSize <= 0) return;
        if (!GeneralLossAndIndexReady)
        {
            PortableFusedIndexKernels.EmbeddingBackwardFromFloatIds(this, gradOutput, ids, gradTable, numIndices, embeddingDim, vocabSize);
            return;
        }
        DispatchGeneralLossAndIndex("embedding_backward_float_ids", GeneralOpsGroups1D(total),
            new[] { gradOutput, ids, gradTable }, new[] { numIndices, embeddingDim, vocabSize });
    }

    void IFusedIndexKernels.EmbeddingBackwardFromFloatIdsDeterministic(IGpuBuffer gradOutput, IGpuBuffer ids, IGpuBuffer links, IGpuBuffer gradTable, int numIndices, int embeddingDim, int vocabSize)
    {
        long total = (long)numIndices * embeddingDim;
        if (total <= 0 || vocabSize <= 0) return;
        if (!GeneralLossAndIndexReady)
        {
            PortableFusedIndexKernels.EmbeddingBackwardFromFloatIds(this, gradOutput, ids, gradTable, numIndices, embeddingDim, vocabSize);
            return;
        }
        // Bitonic sort of positions by (id, position) into links[2N, 2N + P); encoders on one queue run in order.
        int sortSize = FloatIdEmbeddingLinks.SortSize(numIndices);
        DispatchGeneralLossAndIndex("embedding_float_ids_sort_init", GeneralOpsGroups1D(sortSize),
            new[] { links }, new[] { numIndices, sortSize });
        for (int k = 2; k <= sortSize; k <<= 1)
            for (int j = k >> 1; j > 0; j >>= 1)
                DispatchGeneralLossAndIndex("embedding_float_ids_sort_step", GeneralOpsGroups1D(sortSize),
                    new[] { ids, links }, new[] { numIndices, sortSize, j, k });
        DispatchGeneralLossAndIndex("embedding_float_ids_links_from_sorted", GeneralOpsGroups1D(numIndices),
            new[] { ids, links }, new[] { numIndices });
        DispatchGeneralLossAndIndex("embedding_backward_float_ids_det", GeneralOpsGroups1D(total),
            new[] { gradOutput, ids, links, gradTable }, new[] { numIndices, embeddingDim, vocabSize });
    }
}
