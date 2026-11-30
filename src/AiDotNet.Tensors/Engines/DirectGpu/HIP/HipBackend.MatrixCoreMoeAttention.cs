// Copyright (c) CrowdTrainer LLC. All rights reserved.
// MFMA MoE grouped GEMMs and fused-attention forward on CDNA (#1747 step F): HipMatrixCoreMoeAttentionKernels.
using System;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

public sealed partial class HipBackend
{
    private IntPtr _matrixCoreMoeAttentionModule;
    private int _matrixCoreMoeAttentionState;

    /// <summary>Whether the MFMA MoE / attention module is built (CDNA only; compiled on first use) and
    /// <see cref="HipMatrixCoreOptions.EnableTunedKernels"/> is on.</summary>
    private bool MatrixCoreMoeAttentionReady => HipMatrixCoreOptions.EnableTunedKernels && HipMfmaKernel.SupportsMfma(_architecture)
        && EnsureMatrixCoreModule(ref _matrixCoreMoeAttentionState, ref _matrixCoreMoeAttentionModule,
            HipMatrixCoreMoeAttentionKernels.ModuleName, HipMatrixCoreMoeAttentionKernels.GetSource(),
            HipMatrixCoreMoeAttentionKernels.GetKernelNames());

    /// <summary>The kernel that runs <paramref name="kernelName"/> of MoeKernelTemplate: its MFMA twin for the forward
    /// grouped GEMMs on CDNA, otherwise itself.</summary>
    private string MatrixCoreMoeKernel(string kernelName)
    {
        if (kernelName == MoeKernelTemplate.Up && MatrixCoreMoeAttentionReady) return HipMatrixCoreMoeAttentionKernels.MoeUp;
        if (kernelName == MoeKernelTemplate.Down && MatrixCoreMoeAttentionReady) return HipMatrixCoreMoeAttentionKernels.MoeDown;
        return kernelName;
    }

    /// <summary>The MFMA fused-attention forward (o and lse as fa_p_lse / fa_p_out define them); false when it does not
    /// apply (not CDNA, head dim above 128, module unavailable).</summary>
    private unsafe bool TryMatrixCoreAttentionForward(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer o, IGpuBuffer lse,
        IGpuBuffer? mask, in FusedAttentionParams p, int headDim)
    {
        if (headDim <= 0 || headDim > HipMatrixCoreMoeAttentionKernels.MaxAttentionHeadDim || !MatrixCoreMoeAttentionReady)
            return false;
        if (p.Sq <= 0 || p.B * p.H <= 0) return true;
        IntPtr pq = q.Handle, pk = k.Handle, pv = v.Handle, pm = mask?.Handle ?? IntPtr.Zero, po = o.Handle, pl = lse.Handle;
        int h = p.H, sq = p.Sq, sk = p.Sk, d = headDim, causal = p.Causal, coff = p.CausalOffset, hasMask = p.HasMask;
        long qb = p.Qb, qh = p.Qh, qr = p.Qr, kb = p.Kb, kh = p.Kh, kr = p.Kr, vb = p.Vb, vh = p.Vh, vr = p.Vr;
        long ob = p.Ob, oh = p.Oh, orw = p.Or, mb = p.Mb, mh = p.Mh, mi = p.Mi, mj = p.Mj;
        float scale = p.Scale, cap = p.Softcap;
        void** args = stackalloc void*[31];
        args[0] = &pq; args[1] = &pk; args[2] = &pv; args[3] = &pm; args[4] = &po; args[5] = &pl;
        args[6] = &h; args[7] = &sq; args[8] = &sk; args[9] = &d;
        args[10] = &qb; args[11] = &qh; args[12] = &qr; args[13] = &kb; args[14] = &kh; args[15] = &kr;
        args[16] = &vb; args[17] = &vh; args[18] = &vr; args[19] = &ob; args[20] = &oh; args[21] = &orw;
        args[22] = &mb; args[23] = &mh; args[24] = &mi; args[25] = &mj;
        args[26] = &scale; args[27] = &cap; args[28] = &causal; args[29] = &coff; args[30] = &hasMask;
        LaunchOn(_kernelCache[HipMatrixCoreMoeAttentionKernels.AttentionKernel(headDim)],
            (uint)((sq + HipMatrixCoreMoeAttentionKernels.AttentionRows - 1) / HipMatrixCoreMoeAttentionKernels.AttentionRows),
            (uint)(p.B * p.H), HipMatrixCoreMoeAttentionKernels.AttentionBlock, args, _stream);
        return true;
    }

    private void DisposeMatrixCoreMoeAttentionModule()
    {
        if (_matrixCoreMoeAttentionModule != IntPtr.Zero)
        {
            UnloadModule(_matrixCoreMoeAttentionModule);
            _matrixCoreMoeAttentionModule = IntPtr.Zero;
        }
    }
}
