// Copyright (c) CrowdTrainer LLC. All rights reserved.
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

// Native OpenCL class-gather/scatter and float-ID embedding kernels (OpenClGeneralLossAndIndexKernels),
// falling back to PortableFusedIndexKernels only when the module fails to compile.
public sealed partial class OpenClBackend : IFusedIndexKernels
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
        var kernel = _kernelCache["gather_class_values"];
        kernel.SetArg(0, BufferHandle(values));
        kernel.SetArg(1, BufferHandle(classIndices));
        kernel.SetArg(2, BufferHandle(output));
        kernel.SetArg(3, rows);
        kernel.SetArg(4, numClasses);
        kernel.Execute1D(GeneralOpsGlobalSize1D(rows), OpenClGeneralLossAndIndexKernels.GroupSize);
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
        var kernel = _kernelCache["scatter_class_grad"];
        kernel.SetArg(0, BufferHandle(gradOutput));
        kernel.SetArg(1, BufferHandle(classIndices));
        kernel.SetArg(2, BufferHandle(grad));
        kernel.SetArg(3, rows);
        kernel.SetArg(4, numClasses);
        kernel.Execute1D(GeneralOpsGlobalSize1D(total), OpenClGeneralLossAndIndexKernels.GroupSize);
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
        LaunchOpenClFloatIdEmbedding("embedding_forward_float_ids", ids, table, output, numIndices, embeddingDim, vocabSize);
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
        LaunchOpenClFloatIdEmbedding("embedding_backward_float_ids", gradOutput, ids, gradTable, numIndices, embeddingDim, vocabSize);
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
        // Bitonic sort of positions by (id, position) into links[2N, 2N + P); the in-order queue runs the steps in
        // sequence.
        int sortSize = FloatIdEmbeddingLinks.SortSize(numIndices);
        var initKernel = _kernelCache["embedding_float_ids_sort_init"];
        initKernel.SetArg(0, BufferHandle(links));
        initKernel.SetArg(1, numIndices);
        initKernel.SetArg(2, sortSize);
        initKernel.Execute1D(GeneralOpsGlobalSize1D(sortSize), OpenClGeneralLossAndIndexKernels.GroupSize);

        var stepKernel = _kernelCache["embedding_float_ids_sort_step"];
        for (int k = 2; k <= sortSize; k <<= 1)
        {
            for (int j = k >> 1; j > 0; j >>= 1)
            {
                // Every argument is bound right before each launch, as every other launch here does: the kernel
                // object is shared, so arguments left over from an earlier step may be another call's.
                stepKernel.SetArg(0, BufferHandle(ids));
                stepKernel.SetArg(1, BufferHandle(links));
                stepKernel.SetArg(2, numIndices);
                stepKernel.SetArg(3, sortSize);
                stepKernel.SetArg(4, j);
                stepKernel.SetArg(5, k);
                stepKernel.Execute1D(GeneralOpsGlobalSize1D(sortSize), OpenClGeneralLossAndIndexKernels.GroupSize);
            }
        }

        var linkKernel = _kernelCache["embedding_float_ids_links_from_sorted"];
        linkKernel.SetArg(0, BufferHandle(ids));
        linkKernel.SetArg(1, BufferHandle(links));
        linkKernel.SetArg(2, numIndices);
        linkKernel.Execute1D(GeneralOpsGlobalSize1D(numIndices), OpenClGeneralLossAndIndexKernels.GroupSize);

        var sumKernel = _kernelCache["embedding_backward_float_ids_det"];
        sumKernel.SetArg(0, BufferHandle(gradOutput));
        sumKernel.SetArg(1, BufferHandle(ids));
        sumKernel.SetArg(2, BufferHandle(links));
        sumKernel.SetArg(3, BufferHandle(gradTable));
        sumKernel.SetArg(4, numIndices);
        sumKernel.SetArg(5, embeddingDim);
        sumKernel.SetArg(6, vocabSize);
        sumKernel.Execute1D(GeneralOpsGlobalSize1D(total), OpenClGeneralLossAndIndexKernels.GroupSize);
    }

    private void LaunchOpenClFloatIdEmbedding(string name, IGpuBuffer first, IGpuBuffer second, IGpuBuffer output,
        int numIndices, int embeddingDim, int vocabSize)
    {
        var kernel = _kernelCache[name];
        kernel.SetArg(0, BufferHandle(first));
        kernel.SetArg(1, BufferHandle(second));
        kernel.SetArg(2, BufferHandle(output));
        kernel.SetArg(3, numIndices);
        kernel.SetArg(4, embeddingDim);
        kernel.SetArg(5, vocabSize);
        kernel.Execute1D(GeneralOpsGlobalSize1D((long)numIndices * embeddingDim), OpenClGeneralLossAndIndexKernels.GroupSize);
    }
}
