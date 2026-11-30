// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Shared kernel constants for fused knowledge distillation operations across all DirectGpu backends.
/// </summary>
internal static class KnowledgeDistillationKernelLimits
{
    /// <summary>
    /// Maximum <c>K</c> handled directly inside the single-workgroup fused sparse Top-K and temperature-softmax Top-K
    /// kernels across CUDA, HIP, OpenCL, Vulkan, Metal, and WebGPU. Larger <c>K</c> values fall back cleanly to composed
    /// GPU operations.
    /// </summary>
    internal const int MaxFusedTopK = 256;

    /// <summary>
    /// Number of <see cref="float"/> elements stored per row in <c>rowStats</c> for full-vocabulary distillation:
    /// <c>[lseStudentTemp, lseTeacherTemp, lseStudentHard, rowTotalLoss]</c>.
    /// </summary>
    internal const int FullRowStatsStride = 4;

    /// <summary>
    /// Number of <see cref="float"/> elements stored per row in <c>rowStats</c> for sparse Top-K + tail-bucket distillation:
    /// <c>[lseStudentTemp, lseStudentHard, teacherTopMass, teacherTailMass, logStudentTailProb, rowTotalLoss]</c>.
    /// </summary>
    internal const int SparseRowStatsStride = 6;
}

/// <summary>
/// Fused full-vocabulary and sparse Top-K + tail-bucket knowledge distillation GPU kernels implemented natively
/// across all six DirectGpu backends (CUDA, HIP, OpenCL, Vulkan, Metal, and WebGPU) with zero <c>[rows, cols]</c>
/// intermediate allocations and zero host synchronizations.
/// </summary>
internal interface IKnowledgeDistillationBackend
{
    /// <summary>
    /// Computes the forward pass of full-vocabulary temperature-scaled KL + optional hard cross-entropy distillation loss,
    /// writing per-row statistics to <paramref name="rowStats"/> (<c>4 * rows</c> floats) and the batch-mean scalar loss
    /// to <paramref name="lossOut"/>[0].
    /// </summary>
    bool TryDistillationLossForward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherLogits,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer lossOut,
        int rows,
        int cols,
        float temperature,
        float alpha);

    /// <summary>
    /// Computes the one-pass backward gradient with respect to <paramref name="studentLogits"/> for full-vocabulary
    /// distillation loss, overwriting <paramref name="gradStudentLogits"/> or accumulating when <paramref name="add"/> is true.
    /// </summary>
    bool TryDistillationLossBackward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherLogits,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer gradOutput,
        IGpuBuffer gradStudentLogits,
        int rows,
        int cols,
        float temperature,
        float alpha,
        bool add);

    /// <summary>
    /// Computes the forward pass of <c>(K + 1)</c>-outcome sparse Top-K + remainder tail-bucket distillation loss in
    /// <c>O(cols + k)</c> time per row, writing per-row statistics to <paramref name="rowStats"/> (<c>6 * rows</c> floats)
    /// and the batch-mean scalar loss to <paramref name="lossOut"/>[0].
    /// </summary>
    bool TrySparseTopKDistillationLossForward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer lossOut,
        int rows,
        int cols,
        int k,
        float temperature,
        float alpha);

    /// <summary>
    /// Computes the <c>O(cols + k)</c> backward gradient with respect to <paramref name="studentLogits"/> for sparse Top-K
    /// + tail-bucket distillation loss, overwriting <paramref name="gradStudentLogits"/> or accumulating when <paramref name="add"/> is true.
    /// </summary>
    bool TrySparseTopKDistillationLossBackward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer gradOutput,
        IGpuBuffer gradStudentLogits,
        int rows,
        int cols,
        int k,
        float temperature,
        float alpha,
        bool add);

    /// <summary>
    /// Extracts the exact top-<paramref name="k"/> (<c>1 &lt;= k &lt;= min(256, cols)</c>) temperature-scaled softmax
    /// probabilities (<paramref name="topProbs"/>, float32) and class indices (<paramref name="topIndices"/>, raw int32)
    /// per row in descending order without allocating a <c>[rows, cols]</c> probability buffer.
    /// </summary>
    bool TryTemperatureSoftmaxTopK(
        IGpuBuffer logits,
        IGpuBuffer topProbs,
        IGpuBuffer topIndices,
        int rows,
        int cols,
        int k,
        float temperature);
}
