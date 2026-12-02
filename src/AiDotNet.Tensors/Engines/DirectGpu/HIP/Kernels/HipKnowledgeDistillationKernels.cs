// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

/// <summary>
/// Fused HIP kernels for full-vocabulary knowledge distillation, sparse Top-K + tail-bucket
/// knowledge distillation, and temperature-scaled softmax Top-K extraction.
/// Uses wavefront-agnostic shared-memory reductions compatible across CDNA (wave64) and RDNA (wave32).
/// </summary>
internal static class HipKnowledgeDistillationKernels
{
    public static string[] GetKernelNames() => new[]
    {
        "kd_reduce_loss_strided_f32",
        "kd_accumulate_components_f32",
        "kd_full_fwd_dense_f32",
        "kd_full_fwd_index_f32",
        "kd_full_bwd_dense_f32",
        "kd_full_bwd_index_f32",
        "kd_sparse_fwd_dense_f32",
        "kd_sparse_fwd_index_f32",
        "kd_sparse_bwd_dense_f32",
        "kd_sparse_bwd_index_f32",
        "kd_sparse_bwd_teacher_f32",
        "kd_temp_softmax_topk_f32",
    };

    public static string GetSource() => DistillationLossComponents.CKernelDefines
        // An embedded resource: as a literal the text counted against the assembly's user-string heap (CS8103).
        + KernelSourceResources.Read("HipKnowledgeDistillation.c");
}
