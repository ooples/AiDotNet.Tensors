// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

// Native HIP class-gather/scatter and float-ID embedding kernels (HipGeneralLossAndIndexKernels),
// falling back to PortableFusedIndexKernels only when the module fails to compile.
public sealed partial class HipBackend : IFusedIndexKernels
{
    bool IFusedIndexKernels.HasClassGatherKernels => GeneralLossAndIndexReady;

    bool IFusedIndexKernels.HasFloatIdEmbeddingKernels => GeneralLossAndIndexReady;

    bool IFusedIndexKernels.HasWhereSelectKernel => true;

    unsafe void IFusedIndexKernels.GatherClassValues(IGpuBuffer values, IGpuBuffer classIndices, IGpuBuffer output, int rows, int numClasses)
    {
        if (rows <= 0) return;
        if (!GeneralLossAndIndexReady)
        {
            PortableFusedIndexKernels.GatherClassValues(this, values, classIndices, output, rows, numClasses);
            return;
        }
        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr v = values.Handle, c = classIndices.Handle, o = output.Handle;
        int r = rows, nc = numClasses;
        void** args = stackalloc void*[5];
        args[0] = &v; args[1] = &c; args[2] = &o; args[3] = &r; args[4] = &nc;
        LaunchKernel(TunedKernel("gather_class_values"), GeneralOpsGrid1D(rows), HipGeneralLossAndIndexKernels.GroupSize, args);
    }

    unsafe void IFusedIndexKernels.ScatterClassGrad(IGpuBuffer gradOutput, IGpuBuffer classIndices, IGpuBuffer grad, int rows, int numClasses)
    {
        long total = (long)rows * numClasses;
        if (total <= 0) return;
        if (!GeneralLossAndIndexReady)
        {
            PortableFusedIndexKernels.ScatterClassGrad(this, gradOutput, classIndices, grad, rows, numClasses);
            return;
        }
        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr g = gradOutput.Handle, c = classIndices.Handle, o = grad.Handle;
        int r = rows, nc = numClasses;
        void** args = stackalloc void*[5];
        args[0] = &g; args[1] = &c; args[2] = &o; args[3] = &r; args[4] = &nc;
        LaunchKernel(TunedKernel("scatter_class_grad"), GeneralOpsGrid1D(total), HipGeneralLossAndIndexKernels.GroupSize, args);
    }

    unsafe void IFusedIndexKernels.EmbeddingFromFloatIds(IGpuBuffer ids, IGpuBuffer table, IGpuBuffer output, int numIndices, int embeddingDim, int vocabSize)
    {
        long total = (long)numIndices * embeddingDim;
        if (total <= 0) return;
        if (!GeneralLossAndIndexReady)
        {
            PortableFusedIndexKernels.EmbeddingFromFloatIds(this, ids, table, output, numIndices, embeddingDim, vocabSize);
            return;
        }
        LaunchHipFloatIdEmbedding("embedding_forward_float_ids", ids, table, output, numIndices, embeddingDim, vocabSize);
    }

    unsafe void IFusedIndexKernels.EmbeddingBackwardFromFloatIds(IGpuBuffer gradOutput, IGpuBuffer ids, IGpuBuffer gradTable, int numIndices, int embeddingDim, int vocabSize)
    {
        long total = (long)numIndices * embeddingDim;
        if (total <= 0 || vocabSize <= 0) return;
        if (!GeneralLossAndIndexReady)
        {
            PortableFusedIndexKernels.EmbeddingBackwardFromFloatIds(this, gradOutput, ids, gradTable, numIndices, embeddingDim, vocabSize);
            return;
        }
        LaunchHipFloatIdEmbedding("embedding_backward_float_ids", gradOutput, ids, gradTable, numIndices, embeddingDim, vocabSize);
    }

    unsafe void IFusedIndexKernels.EmbeddingBackwardFromFloatIdsDeterministic(IGpuBuffer gradOutput, IGpuBuffer ids, IGpuBuffer links, IGpuBuffer gradTable, int numIndices, int embeddingDim, int vocabSize)
    {
        long total = (long)numIndices * embeddingDim;
        if (total <= 0 || vocabSize <= 0) return;
        if (!GeneralLossAndIndexReady)
        {
            PortableFusedIndexKernels.EmbeddingBackwardFromFloatIds(this, gradOutput, ids, gradTable, numIndices, embeddingDim, vocabSize);
            return;
        }
        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr go = gradOutput.Handle, id = ids.Handle, lnk = links.Handle, gt = gradTable.Handle;
        int n = numIndices, d = embeddingDim, v = vocabSize;
        // Bitonic sort of positions by (id, position) into links[2N, 2N + P); launches on one stream run in order.
        int p = FloatIdEmbeddingLinks.SortSize(numIndices), sj = 0, sk = 0;
        void** initArgs = stackalloc void*[3];
        initArgs[0] = &lnk; initArgs[1] = &n; initArgs[2] = &p;
        LaunchKernel(TunedKernel("embedding_float_ids_sort_init"), GeneralOpsGrid1D(p), HipGeneralLossAndIndexKernels.GroupSize, initArgs);
        var stepKernel = TunedKernel("embedding_float_ids_sort_step");
        void** stepArgs = stackalloc void*[6];
        stepArgs[0] = &id; stepArgs[1] = &lnk; stepArgs[2] = &n; stepArgs[3] = &p; stepArgs[4] = &sj; stepArgs[5] = &sk;
        for (sk = 2; sk <= p; sk <<= 1)
            for (sj = sk >> 1; sj > 0; sj >>= 1)
                LaunchKernel(stepKernel, GeneralOpsGrid1D(p), HipGeneralLossAndIndexKernels.GroupSize, stepArgs);

        void** linkArgs = stackalloc void*[3];
        linkArgs[0] = &id; linkArgs[1] = &lnk; linkArgs[2] = &n;
        LaunchKernel(TunedKernel("embedding_float_ids_links_from_sorted"), GeneralOpsGrid1D(numIndices), HipGeneralLossAndIndexKernels.GroupSize, linkArgs);

        void** sumArgs = stackalloc void*[7];
        sumArgs[0] = &go; sumArgs[1] = &id; sumArgs[2] = &lnk; sumArgs[3] = &gt;
        sumArgs[4] = &n; sumArgs[5] = &d; sumArgs[6] = &v;
        LaunchKernel(TunedKernel("embedding_backward_float_ids_det"), GeneralOpsGrid1D(total), HipGeneralLossAndIndexKernels.GroupSize, sumArgs);
    }

    private unsafe void LaunchHipFloatIdEmbedding(string name, IGpuBuffer first, IGpuBuffer second, IGpuBuffer output,
        int numIndices, int embeddingDim, int vocabSize)
    {
        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr a = first.Handle, b = second.Handle, o = output.Handle;
        int n = numIndices, d = embeddingDim, v = vocabSize;
        void** args = stackalloc void*[6];
        args[0] = &a; args[1] = &b; args[2] = &o; args[3] = &n; args[4] = &d; args[5] = &v;
        LaunchKernel(TunedKernel(name), GeneralOpsGrid1D((long)numIndices * embeddingDim), HipGeneralLossAndIndexKernels.GroupSize, args);
    }
}
