// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Slot layout of the component accumulator that <see cref="IEngine.TensorDistillationKlCrossEntropy{T}(LinearAlgebra.Tensor{T}, LinearAlgebra.Tensor{T}, LinearAlgebra.Tensor{T}?, LinearAlgebra.Tensor{int}?, double, double, LinearAlgebra.Tensor{T}?)"/>
/// and <see cref="IEngine.TensorSparseTopKTailDistillationLoss{T}(LinearAlgebra.Tensor{T}, LinearAlgebra.Tensor{T}, LinearAlgebra.Tensor{int}, LinearAlgebra.Tensor{T}?, LinearAlgebra.Tensor{int}?, double, double, LinearAlgebra.Tensor{T}?)"/>
/// add to. Every slot holds a sum over rows, so a caller divides by <see cref="Rows"/> (or <see cref="LabeledRows"/>
/// for <see cref="HardCrossEntropy"/>) when it reads the accumulator, typically once per epoch or log interval.
/// </summary>
/// <remarks>
/// The components come out of the loss kernel's own pass over the logits (the same softmax and log-sum-exp the loss
/// uses), so requesting them adds no pass over the logits and no host synchronization: the accumulator stays on the
/// engine's device until the caller reads it.
/// </remarks>
public static class DistillationLossComponents
{
    /// <summary>Sum over rows of <c>T^2 * KL(teacher_T || student_T)</c>, the soft term at its usual scale.</summary>
    public const int SoftKlTemperatureScaled = 0;

    /// <summary>Sum over labeled rows of the hard-label cross-entropy at temperature 1 (0 for a row with no hard term).</summary>
    public const int HardCrossEntropy = 1;

    /// <summary>
    /// Sum over rows of the entropy (nats) of the teacher distribution the soft term uses: the temperature-<c>T</c>
    /// softmax for the full loss, the Top-K probabilities plus the tail bucket for the sparse loss.
    /// </summary>
    public const int TeacherEntropy = 2;

    /// <summary>
    /// Number of rows whose student argmax is a teacher argmax (for the sparse loss: whose student argmax is the
    /// teacher's top-1 class).
    /// </summary>
    public const int Top1Agreement = 3;

    /// <summary>Number of rows accumulated.</summary>
    public const int Rows = 4;

    /// <summary>Number of accumulated rows that carried a hard-label term.</summary>
    public const int LabeledRows = 5;

    /// <summary>Length of the accumulator tensor.</summary>
    public const int Count = 6;
}
