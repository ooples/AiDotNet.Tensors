// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

// Native Vulkan GLSL class-gather/scatter and float-ID embedding kernels (VulkanGeneralLossAndIndexKernels),
// falling back to PortableFusedIndexKernels only when shader compilation is unavailable.
public sealed unsafe partial class VulkanBackend : IFusedIndexKernels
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
        DispatchVulkanGeneral1D(VulkanGeneralLossAndIndexKernels.GatherClassValues,
            new[] { unchecked((uint)rows), unchecked((uint)numClasses) },
            rows, values, classIndices, output);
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
        DispatchVulkanGeneral1D(VulkanGeneralLossAndIndexKernels.ScatterClassGrad,
            new[] { unchecked((uint)rows), unchecked((uint)numClasses) },
            total, gradOutput, classIndices, grad);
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
        DispatchVulkanGeneral1D(VulkanGeneralLossAndIndexKernels.EmbeddingForwardFloatIds,
            new[] { unchecked((uint)numIndices), unchecked((uint)embeddingDim), unchecked((uint)vocabSize) },
            total, ids, table, output);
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
        DispatchVulkanGeneral1D(VulkanGeneralLossAndIndexKernels.EmbeddingBackwardFloatIds,
            new[] { unchecked((uint)numIndices), unchecked((uint)embeddingDim), unchecked((uint)vocabSize) },
            total, gradOutput, ids, gradTable);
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
        DispatchVulkanGeneral1D(VulkanGeneralLossAndIndexKernels.EmbeddingFloatIdsLinks,
            new[] { unchecked((uint)numIndices) },
            numIndices, ids, links);
        DispatchVulkanGeneral1D(VulkanGeneralLossAndIndexKernels.EmbeddingBackwardFloatIdsDet,
            new[] { unchecked((uint)numIndices), unchecked((uint)embeddingDim), unchecked((uint)vocabSize) },
            total, gradOutput, ids, links, gradTable);
    }
}
