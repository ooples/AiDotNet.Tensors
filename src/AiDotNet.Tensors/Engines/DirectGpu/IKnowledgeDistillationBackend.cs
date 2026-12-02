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
    /// <c>[maxStudent, logSumExpStudentShifted, maxTeacher, logSumExpTeacherShifted, logSumExpStudentHardShifted, rowTotalLoss]</c>.
    /// </summary>
    internal const int FullRowStatsStride = 6;

    /// <summary>
    /// Zero-based slot index within each row of <c>rowStats</c> holding <c>rowTotalLoss</c> for full-vocabulary distillation.
    /// </summary>
    internal const int FullRowLossSlot = 5;

    /// <summary>
    /// Number of <see cref="float"/> elements stored per row in <c>rowStats</c> for sparse Top-K + tail-bucket distillation
    /// (8-float aligned): <c>[maxStudent, logSumExpStudentShifted, logSumExpStudentHardShifted, teacherTopMass, teacherTailMass, logStudentTailProb, rowTotalLoss, pad]</c>.
    /// </summary>
    internal const int SparseRowStatsStride = 8;

    /// <summary>
    /// Zero-based slot index within each row of <c>rowStats</c> holding <c>rowTotalLoss</c> for sparse Top-K distillation.
    /// </summary>
    internal const int SparseRowLossSlot = 6;

    /// <summary>
    /// Number of <see cref="float"/> elements a forward kernel writes per row, at <c>componentOffset + row * 6</c> in
    /// <c>rowStats</c>, when loss components are requested (see <see cref="DistillationLossComponents"/> for the slots).
    /// The region follows the row statistics, so the backward kernels, which read only the statistics, are unaffected.
    /// </summary>
    internal const int ComponentStride = DistillationLossComponents.Count;
}

/// <summary>
/// Fused full-vocabulary and sparse Top-K + tail-bucket knowledge distillation GPU kernels implemented natively
/// across all six DirectGpu backends (CUDA, HIP, OpenCL, Vulkan, Metal, and WebGPU) with zero <c>[rows, cols]</c>
/// intermediate allocations and zero host synchronizations.
/// </summary>
/// <remarks>
/// <para><b>Index Validation Contract:</b></para>
/// <list type="bullet">
/// <item><description>Host-backed <c>trueTargetIndices</c> (<c>&gt;= cols</c>) and <c>teacherTopIndices</c> (out-of-range or duplicate within a row)
/// are validated eagerly by the engine to match <see cref="CpuEngine"/> exception semantics (<see cref="System.ArgumentOutOfRangeException"/> / <see cref="System.ArgumentException"/>).</description></item>
/// <item><description>Negative entries in <c>trueTargetIndices</c> (<c>&lt; 0</c>, such as <c>-1</c> or <c>-100</c>) act as padding ignore-indices contributing zero hard loss and zero hard gradient.</description></item>
/// <item><description>For device-produced index buffers in compiled graphs, all six backends enforce defensive in-kernel bounds guards (<c>0 &lt;= idx &lt; cols</c>) so out-of-range indices never read or write out-of-bounds device memory.</description></item>
/// </list>
/// </remarks>
internal interface IKnowledgeDistillationBackend
{
    /// <summary>Whether this backend accepts a resident accumulator in its forward command.</summary>
    bool AccumulatesComponentsInForward { get; }

    /// <summary>
    /// Computes the forward pass of full-vocabulary temperature-scaled KL + optional hard cross-entropy distillation loss,
    /// writing per-row statistics to <paramref name="rowStats"/> (<c>6 * rows</c> floats) and the batch-mean scalar loss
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
        float alpha,
        int componentOffset = 0,
        IGpuBuffer? inlineAccumulator = null);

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
    /// <c>O(cols + k)</c> time per row, writing per-row statistics to <paramref name="rowStats"/> (<c>8 * rows</c> floats)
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
        float alpha,
        int componentOffset = 0,
        IGpuBuffer? inlineAccumulator = null);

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
    /// Adds each of the <see cref="KnowledgeDistillationKernelLimits.ComponentStride"/> per-row components a forward
    /// pass wrote at <paramref name="componentOffset"/> in <paramref name="rowStats"/>, summed over <paramref name="rows"/>,
    /// into <paramref name="accumulator"/>[0..6) on the device, in stream order and without a host synchronization.
    /// </summary>
    bool TryAccumulateDistillationComponents(
        IGpuBuffer rowStats,
        int componentOffset,
        int rows,
        IGpuBuffer accumulator);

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

/// <summary>
/// Gradient of the sparse Top-K + tail-bucket distillation loss with respect to the teacher's Top-K probabilities,
/// computed on the device from the row statistics the sparse forward wrote, so a trainable teacher's gradient never
/// leaves the device.
/// </summary>
/// <remarks>
/// The loss per row is the KL divergence over the <c>K + 1</c> outcomes (the Top-K classes and the remainder bucket),
/// with the teacher's remainder mass <c>q_tail = max(0, 1 - sum_j q_j)</c>. Its derivative with respect to <c>q_j</c> is
/// <c>(log q_j + 1 - log p_j) - (log q_tail + 1 - log p_tail)</c>, where <c>p</c> is the student's temperature softmax
/// and <c>p_tail</c> its mass outside the Top-K; the tail term is zero when <c>K == cols</c>, when the Top-K mass reaches
/// one, or when <c>q_tail == 0</c>, and the Top-K term is zero for <c>q_j == 0</c>. The result is scaled by
/// <c>upstream * softWeight * T^2 / rows</c> (the batch mean of the soft term). A row whose statistics are NaN yields NaN.
/// </remarks>
internal interface ISparseDistillationTeacherGradientBackend
{
    /// <summary>
    /// Writes (or, when <paramref name="add"/> is true, adds) the gradient with respect to
    /// <paramref name="teacherTopProbs"/> (<c>rows * k</c> floats) into <paramref name="gradTeacherTopProbs"/>.
    /// <paramref name="rowStats"/> is the <see cref="KnowledgeDistillationKernelLimits.SparseRowStatsStride"/>-float
    /// per-row statistics of the sparse forward.
    /// </summary>
    bool TrySparseTopKDistillationTeacherGradient(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices,
        IGpuBuffer rowStats,
        IGpuBuffer gradOutput,
        IGpuBuffer gradTeacherTopProbs,
        int rows,
        int cols,
        int k,
        float temperature,
        float softWeight,
        bool add);
}
