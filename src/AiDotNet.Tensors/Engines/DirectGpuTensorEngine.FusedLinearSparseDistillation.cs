using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// GPU dispatch of the fused linear readout + sparse top-K tail distillation loss.
/// </summary>
/// <remarks>
/// <para>A composition whose compute steps are engine calls on <c>this</c>, so on a GPU engine they run as device
/// kernels: each row chunk's logits are <see cref="IEngine.TensorMatMul{T}"/> plus the bias, the loss and its logit
/// gradient are <see cref="IEngine.TensorSparseTopKTailDistillationLoss{T}(Tensor{T}, Tensor{T}, Tensor{int}, Tensor{T}?, Tensor{int}?, double, double, Tensor{T}?)"/>
/// and its backward, and the hidden and readout gradients are <see cref="IEngine.TensorMatMulTransposed{T}"/> /
/// <see cref="IEngine.TensorMatMul{T}"/> / <see cref="IEngine.ReduceSum{T}"/>. Row blocks are storage views, so no
/// chunk operand round-trips through the host. Only one chunk of logits exists at a time. A dedicated fused kernel would
/// replace the composition here without changing callers.</para>
/// </remarks>
public partial class DirectGpuTensorEngine
{
    /// <inheritdoc/>
    public override Tensor<T> FusedLinearSparseTopKTailDistillationLoss<T>(
        Tensor<T> hidden,
        Tensor<T> weight,
        Tensor<T>? bias,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<int>? trueTargetIndices = null,
        double temperature = 1.0,
        double alpha = 0.0,
        Tensor<T>? componentAccumulator = null,
        bool computeReadoutGrads = true)
        => base.FusedLinearSparseTopKTailDistillationLoss(
            hidden, weight, bias, teacherTopProbs, teacherTopIndices, trueTargetIndices, temperature, alpha,
            componentAccumulator, computeReadoutGrads);

    /// <summary>The row block as a storage view: device kernels gather it, so no host copy is made.</summary>
    internal override Tensor<T> FusedSparseDistillationRowBlock<T>(Tensor<T> tensor, int start, int rows)
        => TensorNarrow(tensor, 0, start, rows);

    /// <summary>Device-resident ids are copied on the device (no host read); host ids on the host.</summary>
    internal override Tensor<int> FusedSparseDistillationSnapshotIndices(Tensor<int> indices)
    {
        // The backend is read under the op lease, as every sibling override does: without it a concurrent Dispose can
        // release it mid-copy, and StrictGpuLeases rejects the read.
        using var lease = EnterGpuOp();
        return TryGetBackend(out var backend) ? SnapshotIndices(backend, indices) : base.FusedSparseDistillationSnapshotIndices(indices);
    }
}
