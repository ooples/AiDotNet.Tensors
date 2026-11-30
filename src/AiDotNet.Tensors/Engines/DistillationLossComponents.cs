// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Slot layout of the component accumulator that <see cref="IEngine.TensorDistillationKlCrossEntropy{T}(LinearAlgebra.Tensor{T}, LinearAlgebra.Tensor{T}, LinearAlgebra.Tensor{T}?, LinearAlgebra.Tensor{int}?, double, double, LinearAlgebra.Tensor{T}?)"/>
/// and <see cref="IEngine.TensorSparseTopKTailDistillationLoss{T}(LinearAlgebra.Tensor{T}, LinearAlgebra.Tensor{T}, LinearAlgebra.Tensor{int}, LinearAlgebra.Tensor{T}?, LinearAlgebra.Tensor{int}?, double, double, LinearAlgebra.Tensor{T}?)"/>
/// add to. Every slot holds a sum over rows, so a caller divides by <see cref="Rows"/> (or <see cref="LabeledRows"/>
/// for <see cref="HardCrossEntropy"/>) when it reads the accumulator, typically once per epoch or log interval.
/// </summary>
/// <remarks>
/// Supported fused kernels collect components during the forward pass and update a contiguous device accumulator
/// without a host read. Decomposed execution can make extra passes, including for agreement. A sliced accumulator
/// or backend fallback can require host transfers. For FP32, each row counter independently becomes NaN when its
/// total exceeds <see cref="MaxExactFloatCount"/>. Reset the accumulator between logging windows to restart counting.
/// </remarks>
public static class DistillationLossComponents
{
    internal static readonly string CKernelDefines = $@"
#define KD_SOFT_KL {SoftKlTemperatureScaled}
#define KD_HARD_CE {HardCrossEntropy}
#define KD_ENTROPY {TeacherEntropy}
#define KD_AGREEMENT {Top1Agreement}
#define KD_ROWS {Rows}
#define KD_LABELED_ROWS {LabeledRows}
#define KD_COUNT {Count}
#define KD_MAX_EXACT_COUNT {MaxExactFloatCount}
";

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

    /// <summary>Largest consecutive integer exactly representable by an FP32 counter.</summary>
    public const int MaxExactFloatCount = 1 << 24;

    /// <summary>Length of the accumulator tensor.</summary>
    public const int Count = 6;
}
