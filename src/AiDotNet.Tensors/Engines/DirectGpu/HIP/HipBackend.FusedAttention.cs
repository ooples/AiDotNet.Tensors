// Copyright (c) CrowdTrainer LLC. All rights reserved.
// HIP IFusedAttentionBackend (#1179): the portable fused attention over the shared fa_p_ kernels.
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using P = AiDotNet.Tensors.Engines.DirectGpu.PortableFusedAttention;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

public sealed partial class HipBackend : IFusedAttentionBackend, IFusedAttentionPreference
{
    bool IFusedAttentionPreference.PrefersFusedAttention(int batch, int heads, int seqQ, int seqK, int headDim)
        => P.PrefersFused(batch, heads, seqQ, seqK);

    bool IFusedAttentionBackend.SupportsFusedAttention(int headDim) => P.Supports(headDim);

    void IFusedAttentionBackend.FusedAttentionForward(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer o, IGpuBuffer lse,
        IGpuBuffer? mask, in FusedAttentionParams p, int headDim)
    {
        // CDNA: the MFMA forward (#1747 step F); the backward reads its o and lse through the portable kernels.
        if (!TryMatrixCoreAttentionForward(q, k, v, o, lse, mask, p, headDim))
            P.Forward(this, LaunchBatch, q, k, v, o, lse, mask, p, headDim);
    }

    void IFusedAttentionBackend.FusedAttentionBackward(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer o, IGpuBuffer dO,
        IGpuBuffer lse, IGpuBuffer? mask, IGpuBuffer dQ, IGpuBuffer dK, IGpuBuffer dV, in FusedAttentionParams p, int headDim,
        IGpuBuffer? dQSpan)   // the portable kernels write every dQ element: nothing to zero
        => P.Backward(this, LaunchBatch, q, k, v, o, dO, lse, mask, dQ, dK, dV, p, headDim);
}
