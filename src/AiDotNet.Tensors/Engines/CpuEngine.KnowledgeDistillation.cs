// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    private const float SparseTailFastThresholdFloat = 1e-2f;
    private const double SparseTailFastThresholdDouble = 1e-3;
    private const float ExactFp32ExpZeroCutoff = -104.0f;
    private const int SimdExpTileSize = 256;
    private const long ParallelRowWorkThreshold = 65536L;

    /// <inheritdoc/>
    public virtual Tensor<T> TensorDistillationKlCrossEntropy<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha)
        => DistillationKlCrossEntropyCpuCore(
            studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha, componentAccumulator: null);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorDistillationKlCrossEntropy<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets = null,
        Tensor<int>? trueTargetIndices = null,
        double temperature = 1.0,
        double alpha = 0.0,
        Tensor<T>? componentAccumulator = null)
        => componentAccumulator is null
            ? TensorDistillationKlCrossEntropy(studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha)
            : DistillationKlCrossEntropyCpuCore(studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha, componentAccumulator);

    private protected Tensor<T> DistillationKlCrossEntropyCpuCore<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha,
        Tensor<T>? componentAccumulator)
    {
        ValidateFullDistillation(
            studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha,
            out int rows, out int cols);
        ValidateDistillationComponentAccumulator(componentAccumulator, studentLogits, teacherLogits, trueTargets, trueTargetIndices);

        if (trueTargetIndices is not null && IsEagerHostReadable(trueTargetIndices))
            ValidateHostTargetIndices(trueTargetIndices, rows, cols);

        if (!IsDeviceEngine
            && !IsDeviceResident(studentLogits)
            && !IsDeviceResident(teacherLogits)
            && (trueTargets is null || !IsDeviceResident(trueTargets))
            && (trueTargetIndices is null || !IsDeviceResident(trueTargetIndices)))
        {
            if (studentLogits is Tensor<float> sF && teacherLogits is Tensor<float> tF)
            {
                var lossF = ExecuteFullDistillationCpuFloat(
                    sF, tF, trueTargets as Tensor<float>, trueTargetIndices, rows, cols, temperature, alpha,
                    componentAccumulator as Tensor<float>);
                if (lossF is Tensor<T> typedF)
                    return typedF;
            }

            if (studentLogits is Tensor<double> sD && teacherLogits is Tensor<double> tD)
            {
                var lossD = ExecuteFullDistillationCpuDouble(
                    sD, tD, trueTargets as Tensor<double>, trueTargetIndices, rows, cols, temperature, alpha,
                    componentAccumulator as Tensor<double>);
                if (lossD is Tensor<T> typedD)
                    return typedD;
            }
        }

        return DistillationKlCrossEntropyDecomposed(
            this, studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha, componentAccumulator);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorSparseTopKTailDistillationLoss<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha)
        => SparseTopKTailDistillationLossCpuCore(
            studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha,
            componentAccumulator: null);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorSparseTopKTailDistillationLoss<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets = null,
        Tensor<int>? trueTargetIndices = null,
        double temperature = 1.0,
        double alpha = 0.0,
        Tensor<T>? componentAccumulator = null)
        => componentAccumulator is null
            ? TensorSparseTopKTailDistillationLoss(
                studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha)
            : SparseTopKTailDistillationLossCpuCore(
                studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha, componentAccumulator);

    private protected Tensor<T> SparseTopKTailDistillationLossCpuCore<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha,
        Tensor<T>? componentAccumulator)
    {
        ValidateSparseDistillation(
            studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices,
            temperature, alpha, out int rows, out int cols, out int k);
        ValidateDistillationComponentAccumulator(componentAccumulator, studentLogits, teacherTopProbs, trueTargets, trueTargetIndices, teacherTopIndices);

        if (IsEagerHostReadable(teacherTopIndices))
            ValidateHostSparseTopIndices(teacherTopIndices, rows, cols, k);
        if (trueTargetIndices is not null && IsEagerHostReadable(trueTargetIndices))
            ValidateHostTargetIndices(trueTargetIndices, rows, cols);

        if (!IsDeviceEngine
            && !IsDeviceResident(studentLogits)
            && !IsDeviceResident(teacherTopProbs)
            && !IsDeviceResident(teacherTopIndices)
            && (trueTargets is null || !IsDeviceResident(trueTargets))
            && (trueTargetIndices is null || !IsDeviceResident(trueTargetIndices)))
        {
            if (studentLogits is Tensor<float> sF && teacherTopProbs is Tensor<float> qF)
            {
                var lossF = ExecuteSparseDistillationCpuFloat(
                    sF, qF, teacherTopIndices, trueTargets as Tensor<float>, trueTargetIndices,
                    rows, cols, k, temperature, alpha, componentAccumulator as Tensor<float>);
                if (lossF is Tensor<T> typedF)
                    return typedF;
            }

            if (studentLogits is Tensor<double> sD && teacherTopProbs is Tensor<double> qD)
            {
                var lossD = ExecuteSparseDistillationCpuDouble(
                    sD, qD, teacherTopIndices, trueTargets as Tensor<double>, trueTargetIndices,
                    rows, cols, k, temperature, alpha, componentAccumulator as Tensor<double>);
                if (lossD is Tensor<T> typedD)
                    return typedD;
            }
        }

        return SparseTopKTailDistillationLossDecomposed(
            this, studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha,
            componentAccumulator);
    }

    /// <inheritdoc/>
    public virtual (Tensor<T> TopProbs, Tensor<int> TopIndices) TensorTemperatureSoftmaxTopK<T>(
        Tensor<T> logits,
        double temperature,
        int k)
    {
        ValidateTemperatureSoftmaxTopK(logits, temperature, k, out int rows, out int cols, out int[] outShape);

        // When an autodiff tape is actively recording, compose from differentiable primitives so first-, second-, and
        // third-order gradients propagate seamlessly through both temperature softmax and Top-K selection.
        if (!GraphMode.IsActive && DifferentiableOps.IsRecording<T>())
            return TemperatureSoftmaxTopKDecomposed(this, logits, temperature, k);

        if (!IsDeviceEngine && !IsDeviceResident(logits))
        {
            if (logits is Tensor<float> logitsF)
            {
                var (probsF, idxF) = ExecuteTemperatureSoftmaxTopKCpuFloat(logitsF, rows, cols, k, temperature, outShape);
                if (probsF is Tensor<T> typedF)
                    return (typedF, idxF);
            }

            if (logits is Tensor<double> logitsD)
            {
                var (probsD, idxD) = ExecuteTemperatureSoftmaxTopKCpuDouble(logitsD, rows, cols, k, temperature, outShape);
                if (probsD is Tensor<T> typedD)
                    return (typedD, idxD);
            }
        }

        return TemperatureSoftmaxTopKDecomposed(this, logits, temperature, k);
    }

    // =====================================================================
    // Shared validation & decomposed reference implementations
    // =====================================================================

    private protected static bool IsEagerHostReadable<T>(Tensor<T> tensor)
        => !IsDeviceResident(tensor)
            && !tensor.IsStorageDeferred
            && (tensor.LazySource is null || tensor.LazySource.IsRealized);

    internal static T[] ReadableBacking<T>(Tensor<T> tensor, out int offset)
    {
        if (tensor.IsContiguous)
        {
            var arr = tensor.GetCpuBackingForStridedRead(out offset);
            if (arr is not null)
                return arr;
        }
        offset = 0;
        // Fallback: Contiguous() hands back a fresh row-major tensor for a strided view (or this tensor when it has no
        // CPU array, e.g. device-resident); the writable accessor returns its array without a copy.
        return tensor.Contiguous().GetDataArray();
    }

    private protected static void ValidateFullDistillation<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha,
        out int rows,
        out int cols)
    {
        ValidateDistillationCommon(studentLogits, trueTargets, trueTargetIndices, temperature, alpha, out rows, out cols);
        if (teacherLogits is null)
            throw new ArgumentNullException(nameof(teacherLogits));
        if (!studentLogits._shape.SequenceEqual(teacherLogits._shape))
        {
            throw new ArgumentException(
                $"teacherLogits shape [{string.Join(", ", teacherLogits._shape)}] must match studentLogits shape [{string.Join(", ", studentLogits._shape)}].",
                nameof(teacherLogits));
        }
    }

    private protected static void ValidateSparseDistillation<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha,
        out int rows,
        out int cols,
        out int k)
    {
        ValidateDistillationCommon(studentLogits, trueTargets, trueTargetIndices, temperature, alpha, out rows, out cols);
        if (teacherTopProbs is null)
            throw new ArgumentNullException(nameof(teacherTopProbs));
        if (teacherTopIndices is null)
            throw new ArgumentNullException(nameof(teacherTopIndices));
        if (teacherTopProbs.Rank < 2)
            throw new ArgumentException("teacherTopProbs must have rank 2 or higher.", nameof(teacherTopProbs));
        if (!teacherTopProbs._shape.SequenceEqual(teacherTopIndices._shape))
        {
            throw new ArgumentException(
                $"teacherTopIndices shape [{string.Join(", ", teacherTopIndices._shape)}] must match teacherTopProbs shape [{string.Join(", ", teacherTopProbs._shape)}].",
                nameof(teacherTopIndices));
        }

        k = teacherTopProbs._shape[teacherTopProbs.Rank - 1];
        if (k <= 0 || k > cols)
        {
            throw new ArgumentOutOfRangeException(
                nameof(teacherTopProbs),
                $"Sparse Top-K width ({k}) must lie in [1, {cols}].");
        }

        if (!MatchesRowAndTrailingShape(studentLogits._shape, teacherTopProbs._shape, rows, k, teacherTopProbs.Length))
        {
            throw new ArgumentException(
                $"teacherTopProbs leading dimensions [{string.Join(", ", teacherTopProbs._shape)}] are incompatible with studentLogits [{string.Join(", ", studentLogits._shape)}].",
                nameof(teacherTopProbs));
        }
    }

    private protected static void ValidateTemperatureSoftmaxTopK<T>(
        Tensor<T> logits,
        double temperature,
        int k,
        out int rows,
        out int cols,
        out int[] outShape)
    {
        if (logits is null)
            throw new ArgumentNullException(nameof(logits));
        if (logits.Rank < 2)
            throw new ArgumentException($"logits must have rank 2 or higher; got rank {logits.Rank}.", nameof(logits));
        cols = logits._shape[logits.Rank - 1];
        if (cols <= 0 || logits.Length == 0)
            throw new ArgumentException("logits must have positive dimensions.", nameof(logits));
        rows = logits.Length / cols;
        if ((long)rows * cols > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(logits), "Total logit elements exceed Int32 indexing limits.");
        if (double.IsNaN(temperature) || temperature <= 0.0 || double.IsInfinity(temperature))
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "temperature must be finite and positive (> 0).");
        if (k <= 0 || k > cols)
            throw new ArgumentOutOfRangeException(nameof(k), k, $"k ({k}) must lie within [1, {cols}].");

        outShape = (int[])logits._shape.Clone();
        outShape[outShape.Length - 1] = k;
    }

    private static void ValidateDistillationCommon<T>(
        Tensor<T> studentLogits,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha,
        out int rows,
        out int cols)
    {
        if (studentLogits is null)
            throw new ArgumentNullException(nameof(studentLogits));
        if (studentLogits.Rank < 2)
            throw new ArgumentException($"studentLogits must have rank 2 or higher; got rank {studentLogits.Rank}.", nameof(studentLogits));

        cols = studentLogits._shape[studentLogits.Rank - 1];
        if (cols <= 0 || studentLogits.Length == 0)
            throw new ArgumentException("studentLogits must have positive dimensions.", nameof(studentLogits));
        rows = studentLogits.Length / cols;
        if ((long)rows * cols > int.MaxValue || rows > int.MaxValue / 8)
            throw new ArgumentOutOfRangeException(nameof(studentLogits), "Distillation tensor dimensions exceed Int32 indexing limits.");

        if (double.IsNaN(temperature) || temperature <= 0.0 || double.IsInfinity(temperature))
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "temperature must be finite and positive (> 0).");
        if (double.IsNaN(alpha) || alpha < 0.0 || alpha > 1.0)
            throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "alpha must lie within [0, 1].");
        if (trueTargets is not null && trueTargetIndices is not null)
            throw new ArgumentException("Specify at most one of trueTargets or trueTargetIndices, not both.");

        if (trueTargets is not null && !studentLogits._shape.SequenceEqual(trueTargets._shape))
        {
            throw new ArgumentException(
                $"trueTargets shape [{string.Join(", ", trueTargets._shape)}] must match studentLogits shape [{string.Join(", ", studentLogits._shape)}].",
                nameof(trueTargets));
        }

        if (trueTargetIndices is not null && !MatchesTargetIndexShape(studentLogits._shape, trueTargetIndices._shape, rows, trueTargetIndices.Length))
        {
            throw new ArgumentException(
                $"trueTargetIndices shape [{string.Join(", ", trueTargetIndices._shape)}] must match leading dimensions of studentLogits [{string.Join(", ", studentLogits._shape)}].",
                nameof(trueTargetIndices));
        }
    }

    private static bool MatchesRowAndTrailingShape(int[] studentShape, int[] candidateShape, int rows, int trailingWidth, int candidateLength)
    {
        if (candidateLength != (long)rows * trailingWidth)
            return false;
        if (candidateShape.Length == 2 && candidateShape[0] == rows)
            return true;
        return candidateShape.Length == studentShape.Length
            && LeadingDimensionsMatch(studentShape, candidateShape, studentShape.Length - 1);
    }

    private static bool MatchesTargetIndexShape(int[] studentShape, int[] indexShape, int rows, int indexLength)
    {
        if (indexLength != rows)
            return false;
        if (indexShape.Length == 1 && indexShape[0] == rows)
            return true;
        return indexShape.Length == studentShape.Length - 1
            && LeadingDimensionsMatch(studentShape, indexShape, studentShape.Length - 1);
    }

    private static bool LeadingDimensionsMatch(int[] a, int[] b, int count)
    {
        for (int i = 0; i < count; i++)
        {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    internal static void ValidateHostTargetIndices(Tensor<int> targetIndices, int rows, int cols)
    {
        var arr = ReadableBacking(targetIndices, out int off);
        for (int r = 0; r < rows; r++)
        {
            int idx = arr[off + r];
            if (idx >= cols)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(targetIndices),
                    $"Target class index {idx} at row {r} exceeds vocabulary size {cols}.");
            }
        }
    }

    internal static void ValidateHostSparseTopIndices(Tensor<int> topIndices, int rows, int cols, int k)
    {
        var arr = ReadableBacking(topIndices, out int off);
        int[]? stamps = k > 16 ? ArrayPool<int>.Shared.Rent(cols) : null;
        try
        {
            if (stamps is not null)
                Array.Clear(stamps, 0, cols);

            for (int r = 0; r < rows; r++)
            {
                int baseIdx = off + r * k;
                if (stamps is null)
                {
                    for (int j = 0; j < k; j++)
                    {
                        int c = arr[baseIdx + j];
                        if ((uint)c >= (uint)cols)
                        {
                            throw new ArgumentOutOfRangeException(
                                nameof(topIndices),
                                $"Top-K index {c} at row {r}, slot {j} must lie within [0, {cols}).");
                        }
                        for (int m = 0; m < j; m++)
                        {
                            if (arr[baseIdx + m] == c)
                            {
                                throw new ArgumentException(
                                    $"Each row of teacherTopIndices must contain distinct class indices (duplicate {c} at row {r}).",
                                    nameof(topIndices));
                            }
                        }
                    }
                }
                else
                {
                    int token = r + 1;
                    for (int j = 0; j < k; j++)
                    {
                        int c = arr[baseIdx + j];
                        if ((uint)c >= (uint)cols)
                        {
                            throw new ArgumentOutOfRangeException(
                                nameof(topIndices),
                                $"Top-K index {c} at row {r}, slot {j} must lie within [0, {cols}).");
                        }
                        if (stamps[c] == token)
                        {
                            throw new ArgumentException(
                                $"Each row of teacherTopIndices must contain distinct class indices (duplicate {c} at row {r}).",
                                nameof(topIndices));
                        }
                        stamps[c] = token;
                    }
                }
            }
        }
        finally
        {
            if (stamps is not null)
                ArrayPool<int>.Shared.Return(stamps);
        }
    }

    internal static Tensor<T> TemperatureScaledLogSoftmaxSafe<T>(IEngine engine, Tensor<T> logits, double temperature, int classAxis)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var rowMax = engine.StopGradient(engine.ReduceMax(logits, new[] { classAxis }, keepDims: true));
        var shifted = engine.TensorSubtract(logits, engine.TensorBroadcastTo(rowMax, (int[])logits._shape.Clone()));
        var scaled = engine.TensorMultiplyScalar(shifted, numOps.FromDouble(1.0 / temperature));
        return engine.TensorLogSoftmax(scaled, classAxis);
    }

    internal static Tensor<T> ClampNegativeInfinityForZeroMask<T>(IEngine engine, Tensor<T> logProbs)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        double minFinite = typeof(T) == typeof(float)
            ? -float.MaxValue
            : (typeof(T) == typeof(Half) ? -65504.0 : -1e300);
        var floorTensor = Tensor<T>.CreateDefault((int[])logProbs._shape.Clone(), numOps.FromDouble(minFinite));
        return engine.TensorMax(logProbs, floorTensor);
    }

    internal static Tensor<T> DistillationKlCrossEntropyDecomposed<T>(
        IEngine engine,
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha,
        Tensor<T>? componentAccumulator = null)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int classAxis = studentLogits.Rank - 1;
        int cols = studentLogits._shape[classAxis];
        int rows = studentLogits.Length / cols;
        var allAxes = Enumerable.Range(0, studentLogits.Rank).ToArray();

        var stuLogSoft = TemperatureScaledLogSoftmaxSafe(engine, studentLogits, temperature, classAxis);
        var teaLogSoft = TemperatureScaledLogSoftmaxSafe(engine, teacherLogits, temperature, classAxis);
        var teaSoft = engine.TensorExp(teaLogSoft);

        var zero = Tensor<T>.CreateDefault((int[])studentLogits._shape.Clone(), numOps.Zero);
        var posTeaMask = engine.TensorGreaterThan(teaSoft, zero);
        var safeTeaLog = engine.TensorWhere(posTeaMask, teaLogSoft, zero);
        var safeStuLog = engine.TensorWhere(posTeaMask, stuLogSoft, zero);
        var klTerms = engine.TensorMultiply(teaSoft, engine.TensorSubtract(safeTeaLog, safeStuLog));
        var softSum = engine.ReduceSum(klTerms, allAxes, keepDims: false);
        var softLoss = engine.TensorMultiplyScalar(softSum, numOps.FromDouble(temperature * temperature / rows));

        bool hasLabels = (trueTargets is not null || trueTargetIndices is not null) && alpha > 0.0;
        if (!hasLabels)
        {
            if (componentAccumulator is not null)
                AccumulateFullComponentsDecomposed(engine, studentLogits, teacherLogits, teaSoft, safeTeaLog, softSum, null, temperature, rows, 0, componentAccumulator);
            return softLoss;
        }

        int labeledRows = rows;
        Tensor<T> denseLabels = trueTargets ?? BuildDenseTargetsFromIndices<T>(trueTargetIndices, studentLogits._shape, rows, cols, out labeledRows);
        var stuHardShifted = engine.TensorSubtract(
            studentLogits,
            engine.TensorBroadcastTo(engine.StopGradient(engine.ReduceMax(studentLogits, new[] { classAxis }, keepDims: true)), (int[])studentLogits._shape.Clone()));
        var stuHardLog = engine.TensorLogSoftmax(stuHardShifted, classAxis);
        var nonZeroLabels = engine.TensorGreaterThan(engine.TensorAbs(denseLabels), zero);
        var clampedHardLog = ClampNegativeInfinityForZeroMask(engine, stuHardLog);
        var safeHardLog = engine.TensorWhere(nonZeroLabels, stuHardLog, clampedHardLog);
        var hardTerms = engine.TensorNegate(engine.TensorMultiply(denseLabels, safeHardLog));
        var hardSum = engine.ReduceSum(hardTerms, allAxes, keepDims: false);
        var hardLoss = engine.TensorMultiplyScalar(hardSum, numOps.FromDouble(1.0 / rows));
        if (componentAccumulator is not null)
        {
            var componentHardSum = trueTargetIndices is null ? hardSum
                : engine.ReduceSum(engine.TensorWhere(nonZeroLabels, hardTerms, zero), allAxes, keepDims: false);
            AccumulateFullComponentsDecomposed(engine, studentLogits, teacherLogits, teaSoft, safeTeaLog, softSum, componentHardSum, temperature, rows, labeledRows, componentAccumulator);
        }

        if (alpha >= 1.0)
            return hardLoss;

        return engine.TensorAdd(
            engine.TensorMultiplyScalar(hardLoss, numOps.FromDouble(alpha)),
            engine.TensorMultiplyScalar(softLoss, numOps.FromDouble(1.0 - alpha)));
    }

    internal static Tensor<T> SparseTopKTailDistillationLossDecomposed<T>(
        IEngine engine,
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha,
        Tensor<T>? componentAccumulator = null)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int cols = studentLogits._shape[studentLogits.Rank - 1];
        int rows = studentLogits.Length / cols;
        int k = teacherTopProbs._shape[teacherTopProbs.Rank - 1];

        var stu2D = studentLogits.Rank == 2 ? studentLogits : engine.Reshape(studentLogits, new[] { rows, cols });
        var qTop = teacherTopProbs.Rank == 2 ? teacherTopProbs : engine.Reshape(teacherTopProbs, new[] { rows, k });
        var idx2D = teacherTopIndices.Rank == 2 ? teacherTopIndices : engine.Reshape(teacherTopIndices, new[] { rows, k });

        var lsm = TemperatureScaledLogSoftmaxSafe(engine, stu2D, temperature, 1);

        var rowOffsets = engine.TensorBroadcastTo(
            engine.Reshape(engine.TensorArange<int>(0.0, (double)rows * cols, cols), new[] { rows, 1 }),
            new[] { rows, k });
        var flatIdx = engine.Reshape(engine.TensorAdd(rowOffsets, idx2D), new[] { rows * k });
        var stuTopLog = engine.Reshape(
            engine.TensorGather(engine.Reshape(lsm, new[] { rows * cols }), flatIdx, 0),
            new[] { rows, k });

        var zeroTop = Tensor<T>.CreateDefault(new[] { rows, k }, numOps.Zero);
        var oneTop = Tensor<T>.CreateDefault(new[] { rows, k }, numOps.One);
        var posTopMask = engine.TensorGreaterThan(qTop, zeroTop);
        var qTopSafe = engine.TensorWhere(posTopMask, qTop, oneTop);
        var stuTopSafe = engine.TensorWhere(posTopMask, stuTopLog, zeroTop);
        var topKl = engine.TensorMultiply(qTop, engine.TensorSubtract(engine.TensorLog(qTopSafe), stuTopSafe));
        var sumTopKl = engine.ReduceSum(topKl, new[] { 1 }, keepDims: true);

        // Teacher entropy over the (K + 1)-outcome distribution: -sum q log q over the top-K, minus the tail bucket's term.
        var rowEntropy = componentAccumulator is null
            ? null
            : engine.ReduceSum(engine.TensorNegate(engine.TensorMultiply(qTop, engine.TensorLog(qTopSafe))), new[] { 1 }, keepDims: true);
        Tensor<T> rowKl;
        if (k == cols)
        {
            rowKl = sumTopKl;
        }
        else
        {
            var mTeacher = engine.ReduceSum(qTop, new[] { 1 }, keepDims: true);
            var zeroRow = Tensor<T>.CreateDefault(new[] { rows, 1 }, numOps.Zero);
            var oneRow = Tensor<T>.CreateDefault(new[] { rows, 1 }, numOps.One);
            var qTail = engine.TensorMax(engine.TensorAddScalar(engine.TensorNegate(mTeacher), numOps.One), zeroRow);

            // The masked row logsumexp over the unselected classes: exact, and with no [rows, vocab] temporaries on an
            // engine that computes it directly (summing a dense mask built about sixteen of them, forward and backward).
            var logTailStu = engine.As<CpuEngine>() is { } tailEngine
                ? tailEngine.TailLogSumExp(lsm, idx2D)
                : TailLogSumExpComposed(engine, lsm, idx2D);

            var posTailMask = engine.TensorGreaterThan(qTail, zeroRow);
            var qTailSafe = engine.TensorWhere(posTailMask, qTail, oneRow);
            var logTailSafe = engine.TensorWhere(posTailMask, logTailStu, zeroRow);
            var tailKl = engine.TensorMultiply(qTail, engine.TensorSubtract(engine.TensorLog(qTailSafe), logTailSafe));
            rowKl = engine.TensorAdd(sumTopKl, tailKl);
            if (rowEntropy is not null)
                rowEntropy = engine.TensorSubtract(rowEntropy, engine.TensorMultiply(qTail, engine.TensorLog(qTailSafe)));
        }

        var softSum = engine.ReduceSum(rowKl, new[] { 0, 1 }, keepDims: false);
        var softLoss = engine.TensorMultiplyScalar(softSum, numOps.FromDouble(temperature * temperature / rows));

        bool hasLabels = (trueTargets is not null || trueTargetIndices is not null) && alpha > 0.0;
        if (!hasLabels)
        {
            if (componentAccumulator is not null && rowEntropy is not null)
                AccumulateSparseComponentsDecomposed(engine, stu2D, qTop, flatIdx, rowEntropy, softSum, null, temperature, rows, 0, k, componentAccumulator);
            return softLoss;
        }

        int labeledRows = rows;
        Tensor<T> denseLabels = trueTargets is not null
            ? (trueTargets.Rank == 2 ? trueTargets : engine.Reshape(trueTargets, new[] { rows, cols }))
            : BuildDenseTargetsFromIndices<T>(trueTargetIndices, new[] { rows, cols }, rows, cols, out labeledRows);
        var stuHardShifted = engine.TensorSubtract(
            stu2D,
            engine.TensorBroadcastTo(engine.StopGradient(engine.ReduceMax(stu2D, new[] { 1 }, keepDims: true)), new[] { rows, cols }));
        var stuHardLog = engine.TensorLogSoftmax(stuHardShifted, 1);
        var zero2D = Tensor<T>.CreateDefault(new[] { rows, cols }, numOps.Zero);
        var nonZeroLabels = engine.TensorGreaterThan(engine.TensorAbs(denseLabels), zero2D);
        var clampedHardLog = ClampNegativeInfinityForZeroMask(engine, stuHardLog);
        var safeHardLog = engine.TensorWhere(nonZeroLabels, stuHardLog, clampedHardLog);
        var hardTerms = engine.TensorNegate(engine.TensorMultiply(denseLabels, safeHardLog));
        var hardSum = engine.ReduceSum(hardTerms, new[] { 0, 1 }, keepDims: false);
        var hardLoss = engine.TensorMultiplyScalar(hardSum, numOps.FromDouble(1.0 / rows));
        if (componentAccumulator is not null && rowEntropy is not null)
        {
            var componentHardSum = trueTargetIndices is null ? hardSum
                : engine.ReduceSum(engine.TensorWhere(nonZeroLabels, hardTerms, zero2D), new[] { 0, 1 }, keepDims: false);
            AccumulateSparseComponentsDecomposed(engine, stu2D, qTop, flatIdx, rowEntropy, softSum, componentHardSum, temperature, rows, labeledRows, k, componentAccumulator);
        }

        if (alpha >= 1.0)
            return hardLoss;

        return engine.TensorAdd(
            engine.TensorMultiplyScalar(hardLoss, numOps.FromDouble(alpha)),
            engine.TensorMultiplyScalar(softLoss, numOps.FromDouble(1.0 - alpha)));
    }

    internal static (Tensor<T> TopProbs, Tensor<int> TopIndices) TemperatureSoftmaxTopKDecomposed<T>(
        IEngine engine,
        Tensor<T> logits,
        double temperature,
        int k)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int classAxis = logits.Rank - 1;
        var rowMax = engine.StopGradient(engine.ReduceMax(logits, new[] { classAxis }, keepDims: true));
        var shifted = engine.TensorSubtract(logits, engine.TensorBroadcastTo(rowMax, (int[])logits._shape.Clone()));
        var scaled = engine.TensorMultiplyScalar(shifted, numOps.FromDouble(1.0 / temperature));
        var probs = engine.Softmax(scaled, classAxis);
        var topProbs = engine.TensorTopK(probs, k, classAxis, out var topIndices);
        return (topProbs, topIndices);
    }

    private static Tensor<T> BuildBinaryTopMask<T>(
        IEngine engine,
        Interfaces.INumericOperations<T> numOps,
        Tensor<int> flatIdx,
        int rows,
        int cols,
        int k)
    {
        using var noGrad = new NoGradScope<T>();
        var zeros = Tensor<T>.CreateDefault(new[] { rows * cols }, numOps.Zero);
        var ones = Tensor<T>.CreateDefault(new[] { rows * k }, numOps.One);
        var scattered = engine.Reshape(engine.TensorScatterAdd(zeros, flatIdx, ones, 0), new[] { rows, cols });
        var half = Tensor<T>.CreateDefault(new[] { rows, cols }, numOps.FromDouble(0.5));
        return engine.TensorGreaterThan(scattered, half);
    }

    private static Tensor<T> ComputeUnselectedTailLogProb<T>(
        IEngine engine,
        Interfaces.INumericOperations<T> numOps,
        Tensor<T> lsm,
        Tensor<T> isTopBinary,
        int rows,
        int cols)
    {
        var zero = Tensor<T>.CreateDefault(new[] { rows, cols }, numOps.Zero);
        var tailMask = engine.TensorAddScalar(engine.TensorNegate(isTopBinary), numOps.One);
        double minFinite = typeof(T) == typeof(float)
            ? -float.MaxValue
            : (typeof(T) == typeof(Half) ? -65504.0 : -1e300);
        var negFloor = Tensor<T>.CreateDefault(new[] { rows, cols }, numOps.FromDouble(minFinite));
        var lsmForMax = engine.TensorWhere(isTopBinary, negFloor, lsm);
        var maxTailLog = engine.StopGradient(engine.ReduceMax(lsmForMax, new[] { 1 }, keepDims: true));
        var shifted = engine.TensorSubtract(lsmForMax, engine.TensorBroadcastTo(maxTailLog, new[] { rows, cols }));
        var shiftedSafe = engine.TensorWhere(isTopBinary, zero, shifted);
        var tailExp = engine.TensorMultiply(tailMask, engine.TensorExp(shiftedSafe));
        var sumTailExp = engine.ReduceSum(tailExp, new[] { 1 }, keepDims: true);
        return engine.TensorAdd(maxTailLog, engine.TensorLog(sumTailExp));
    }

    private static Tensor<T> BuildDenseTargetsFromIndices<T>(
        Tensor<int>? targetIndices,
        int[] shape,
        int rows,
        int cols,
        out int labeledRows)
    {
        labeledRows = 0;
        var numOps = MathHelper.GetNumericOperations<T>();
        var data = new T[checked(rows * cols)];
        if (targetIndices is null)
            return new Tensor<T>(data, (int[])shape.Clone());

        var idxArr = ReadableBacking(targetIndices, out int idxOff);
        T one = numOps.One;
        for (int r = 0; r < rows; r++)
        {
            int y = idxArr[idxOff + r];
            if (y >= 0 && y < cols)
            {
                data[r * cols + y] = one;
                labeledRows++;
            }
        }
        return new Tensor<T>(data, (int[])shape.Clone());
    }

    private static int[]? BuildDifferentiablePrefixIndices(int prefixCount, int totalOperandCount)
    {
        if (totalOperandCount <= prefixCount)
            return null;
        var indices = new int[prefixCount];
        for (int i = 0; i < prefixCount; i++)
            indices[i] = i;
        return indices;
    }

    private protected static void ValidateDistillationComponentAccumulator<T>(
        Tensor<T>? componentAccumulator, Tensor<T> student, Tensor<T> teacher, Tensor<T>? targets,
        Tensor<int>? targetIndices, Tensor<int>? teacherIndices = null)
    {
        if (componentAccumulator is null) return;
        if (componentAccumulator.Rank != 1 || componentAccumulator.Length != DistillationLossComponents.Count)
        {
            throw new ArgumentException(
                $"The distillation component accumulator must be a rank-1 tensor of length {DistillationLossComponents.Count} "
                + "(indexed by DistillationLossComponents).",
                nameof(componentAccumulator));
        }

        if (SharesInputStorage(student) || SharesInputStorage(teacher) || SharesInputStorage(targets)
            || SharesInputStorage(targetIndices) || SharesInputStorage(teacherIndices))
            throw new ArgumentException("The distillation component accumulator must have storage independent of every loss input.",
                nameof(componentAccumulator));

        bool SharesInputStorage<U>(Tensor<U>? input)
        {
            if (input is null) return false;
            if (ReferenceEquals(componentAccumulator.StorageIdentity, input.StorageIdentity)) return true;
            if (componentAccumulator._storage.TryGetBackingArrayIdentity(out var left, out int leftOffset) && left is not null
                && input._storage.TryGetBackingArrayIdentity(out var right, out int rightOffset) && ReferenceEquals(left, right))
            {
                if (!componentAccumulator.IsContiguous || !input.IsContiguous) return true;
                long start = (long)leftOffset + componentAccumulator.StorageOffset;
                long other = (long)rightOffset + input.StorageOffset;
                if (start < other + input.Length && other < start + componentAccumulator.Length) return true;
            }
            return componentAccumulator._gpuBuffer is { } a && input._gpuBuffer is { } b
                && ReferenceEquals(componentAccumulator._gpuBackend, input._gpuBackend)
                && GpuBufferViewRoot.Same(GpuBufferViewRoot.Of(a), GpuBufferViewRoot.Of(b));
        }
    }

    private protected static Tensor<T> RecordDistillationLoss<T>(LazyTensorScope scope, string name,
        Tensor<T>[] inputs, Tensor<T>? accumulator, int differentiableCount,
        Action<IEngine, Tensor<T>> execute, BackwardFunction<T> backward, object[] state)
    {
        if (accumulator is null)
            return scope.RecordVariadic(LazyNodeType.Custom, name, inputs, Array.Empty<int>(), execute, backward, state,
                BuildDifferentiablePrefixIndices(differentiableCount, inputs.Length));

        // Record the forward's read/write of the accumulator. This captures its prior producer and readers,
        // publishes the write to later consumers and restores trace-time state if recording realizes the forward.
        var operands = new Tensor<T>[inputs.Length + 1];
        Array.Copy(inputs, operands, inputs.Length);
        operands[inputs.Length] = accumulator;
        Tensor<T> value;
        using (GradientTape<T>.NoGrad())
            value = scope.RecordVariadicWritingInPlace(LazyNodeType.Custom, name + ".Forward", operands,
                Array.Empty<int>(), accumulator, execute);

        // Expose the scalar's ordinary loss backward independently of the non-differentiable accumulator update.
        // The graph keeps the forward node's input array, so give the gradient node its own array.
        var lossInputs = (Tensor<T>[])operands.Clone();
        lossInputs[inputs.Length] = value;
        return scope.RecordVariadic(LazyNodeType.Custom, name, lossInputs, Array.Empty<int>(),
            (engine, output) => DirectGpuTensorEngine.CopyResultInto(engine, value, output), backward, state,
            BuildDifferentiablePrefixIndices(differentiableCount, lossInputs.Length));
    }

    private static (Tensor<T> Accumulator, T[] Values)? CreateDistillationComponentRows<T>(Tensor<T>? accumulator, int rows)
    {
        if (accumulator is null) return null;
        return (accumulator, new T[checked(rows * DistillationLossComponents.Count)]);
    }

    // Per-row components [rows, Count] -> batch sums, summed serially in row order so the result is deterministic.
    private protected static void AddDistillationComponentRows<T>(IEngine engine, float[] rowComponents, int rows, Tensor<T> accumulator)
    {
        var sums = new double[DistillationLossComponents.Count];
        for (int r = 0; r < rows; r++)
        {
            int cb = r * DistillationLossComponents.Count;
            for (int i = 0; i < DistillationLossComponents.Count; i++)
                sums[i] += rowComponents[cb + i];
        }
        AddDistillationComponentSums(engine, sums, accumulator);
    }

    private protected static void AddDistillationComponentRows<T>(IEngine engine, double[] rowComponents, int rows, Tensor<T> accumulator)
    {
        var sums = new double[DistillationLossComponents.Count];
        for (int r = 0; r < rows; r++)
        {
            int cb = r * DistillationLossComponents.Count;
            for (int i = 0; i < DistillationLossComponents.Count; i++)
                sums[i] += rowComponents[cb + i];
        }
        AddDistillationComponentSums(engine, sums, accumulator);
    }

    [ScalarKernel("Adds six batch sums into a six-element host accumulator once per loss call.")]
    private static void AddDistillationComponentSums<T>(IEngine engine, double[] sums, Tensor<T> accumulator)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        if (accumulator.IsContiguous && accumulator._gpuBuffer is null && !accumulator.HasPendingGpuData
            && accumulator.GetCpuBackingForContiguousWrite(out int off) is { } arr)
        {
            for (int i = 0; i < DistillationLossComponents.Count; i++)
            {
                if (typeof(T) == typeof(float) && i is DistillationLossComponents.Rows or DistillationLossComponents.LabeledRows
                    && numOps.ToDouble(arr[off + i]) + sums[i] > DistillationLossComponents.MaxExactFloatCount)
                    arr[off + i] = numOps.FromDouble(double.NaN);
                else
                    arr[off + i] = numOps.Add(arr[off + i], numOps.FromDouble(sums[i]));
            }
            accumulator.IncrementVersion();
            return;
        }

        var delta = new T[DistillationLossComponents.Count];
        for (int i = 0; i < delta.Length; i++)
            delta[i] = numOps.FromDouble(sums[i]);
        using (GradientTape<T>.NoGrad())
            AddDistillationDelta(engine, accumulator, new Tensor<T>(delta, new[] { DistillationLossComponents.Count }),
                (int)sums[DistillationLossComponents.Rows], (int)sums[DistillationLossComponents.LabeledRows]);
    }

    // Engine-composed components for the decomposed full-vocabulary path; runs lazily under GraphMode and on device
    // engines, so no host read of the logits is needed.
    private static void AccumulateFullComponentsDecomposed<T>(
        IEngine engine,
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T> teaSoft,
        Tensor<T> safeTeaLog,
        Tensor<T> softKlSum,
        Tensor<T>? hardSum,
        double temperature,
        int rows,
        int labeledRows,
        Tensor<T> accumulator)
    {
        using var noGrad = GradientTape<T>.NoGrad();
        var numOps = MathHelper.GetNumericOperations<T>();
        int classAxis = studentLogits.Rank - 1;
        var allAxes = Enumerable.Range(0, studentLogits.Rank).ToArray();
        var shape = (int[])studentLogits._shape.Clone();
        var entropy = engine.TensorNegate(engine.ReduceSum(engine.TensorMultiply(teaSoft, safeTeaLog), allAxes, keepDims: false));
        var atMaxS = engine.TensorEquals(studentLogits, engine.TensorBroadcastTo(engine.ReduceMax(studentLogits, new[] { classAxis }, keepDims: true), shape));
        var atMaxT = engine.TensorEquals(teacherLogits, engine.TensorBroadcastTo(engine.ReduceMax(teacherLogits, new[] { classAxis }, keepDims: true), shape));
        var agreeRows = engine.ReduceMax(engine.TensorMultiply(atMaxS, atMaxT), new[] { classAxis }, keepDims: false);
        var agreement = engine.ReduceSum(agreeRows, Enumerable.Range(0, agreeRows.Rank).ToArray(), keepDims: false);
        AddComposedComponents(engine, numOps, engine.TensorMultiplyScalar(softKlSum, numOps.FromDouble(temperature * temperature)),
            hardSum, entropy, agreement, rows, labeledRows, accumulator);
    }

    private static void AccumulateSparseComponentsDecomposed<T>(
        IEngine engine,
        Tensor<T> stu2D,
        Tensor<T> qTop,
        Tensor<int> flatTopIdx,
        Tensor<T> rowEntropy,
        Tensor<T> softKlSum,
        Tensor<T>? hardSum,
        double temperature,
        int rows,
        int labeledRows,
        int k,
        Tensor<T> accumulator)
    {
        using var noGrad = GradientTape<T>.NoGrad();
        var numOps = MathHelper.GetNumericOperations<T>();
        int cols = stu2D._shape[1];
        var entropy = engine.ReduceSum(rowEntropy, new[] { 0, 1 }, keepDims: false);
        // Teacher top-1 = the first column holding the row's largest top-K probability; the student agrees when its
        // logit at that class equals the student's row maximum.
        var bestCol = engine.TensorArgMax(qTop, 1);
        var rowBase = engine.TensorArange<int>(0.0, (double)rows * k, k);
        var bestFlat = engine.TensorGather(flatTopIdx, engine.TensorAdd(rowBase, engine.Reshape(bestCol, new[] { rows })), 0);
        var stuAtBest = engine.TensorGather(engine.Reshape(stu2D, new[] { rows * cols }), bestFlat, 0);
        var stuMax = engine.Reshape(engine.ReduceMax(stu2D, new[] { 1 }, keepDims: false), new[] { rows });
        var agreement = engine.ReduceSum(engine.TensorEquals(stuAtBest, stuMax), new[] { 0 }, keepDims: false);
        AddComposedComponents(engine, numOps, engine.TensorMultiplyScalar(softKlSum, numOps.FromDouble(temperature * temperature)),
            hardSum, entropy, agreement, rows, labeledRows, accumulator);
    }

    private static void AddComposedComponents<T>(
        IEngine engine,
        Interfaces.INumericOperations<T> numOps,
        Tensor<T> soft,
        Tensor<T>? hard,
        Tensor<T> entropy,
        Tensor<T> agreement,
        int rows,
        int labeledRows,
        Tensor<T> accumulator)
    {
        var one = new[] { 1 };
        var parts = new[]
        {
            engine.Reshape(soft, one),
            hard is null ? new Tensor<T>(new[] { numOps.Zero }, one) : engine.Reshape(hard, one),
            engine.Reshape(entropy, one),
            engine.Reshape(agreement, one),
            new Tensor<T>(new[] { numOps.FromDouble(rows) }, one),
            new Tensor<T>(new[] { numOps.FromDouble(labeledRows) }, one),
        };
        // On a device engine the sums stay on the device: a resident accumulator takes the device in-place add.
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu) && accumulator is Tensor<float> accF)
            gpu.EnsureDistillationAccumulatorResident(accF);
        AddDistillationDelta(engine, accumulator, engine.TensorConcatenate(parts, 0), rows, labeledRows);
    }

    /// <summary>
    /// Adds a delta that is itself a component accumulator (counts included) into <paramref name="accumulator"/>, with the
    /// counters' exact-float limit: a float count that would pass <see cref="DistillationLossComponents.MaxExactFloatCount"/>
    /// becomes NaN. Engine ops only, so a device-resident delta is never read back.
    /// </summary>
    private protected static void PublishDistillationComponentDelta<T>(IEngine engine, Tensor<T> accumulator, Tensor<T> delta)
    {
        using (GradientTape<T>.NoGrad())
        {
            if (typeof(T) == typeof(float))
            {
                // Max - count is exact for integral counts up to the limit, so the comparison is decided before the FP32
                // addition can round; NaN limits leave the non-counter slots unchanged.
                var ops = MathHelper.GetNumericOperations<T>();
                var max = Enumerable.Repeat(ops.FromDouble(double.NaN), DistillationLossComponents.Count).ToArray();
                max[DistillationLossComponents.Rows] = ops.FromDouble(DistillationLossComponents.MaxExactFloatCount);
                max[DistillationLossComponents.LabeledRows] = ops.FromDouble(DistillationLossComponents.MaxExactFloatCount);
                var limits = engine.TensorSubtract(new Tensor<T>(max, new[] { max.Length }), delta);
                var overLimit = engine.TensorGreaterThan(accumulator, limits);
                delta = engine.TensorWhere(overLimit, Tensor<T>.CreateDefault(new[] { max.Length }, ops.FromDouble(double.NaN)), delta);
            }
            engine.TensorAddInPlace(accumulator, delta);
        }
    }

    private static void AddDistillationDelta<T>(IEngine engine, Tensor<T> accumulator, Tensor<T> delta, int rows, int labeledRows)
    {
        if (typeof(T) == typeof(float))
        {
            // Compare the existing count with the remaining exact capacity before the FP32 addition can round.
            // NaN thresholds leave the four non-counter slots unchanged under the ordered comparison.
            var ops = MathHelper.GetNumericOperations<T>();
            var limits = Enumerable.Repeat(ops.FromDouble(double.NaN), DistillationLossComponents.Count).ToArray();
            limits[DistillationLossComponents.Rows] = ops.FromDouble(DistillationLossComponents.MaxExactFloatCount - rows);
            limits[DistillationLossComponents.LabeledRows] = ops.FromDouble(DistillationLossComponents.MaxExactFloatCount - labeledRows);
            var overLimit = engine.TensorGreaterThan(accumulator, new Tensor<T>(limits, new[] { limits.Length }));
            delta = engine.TensorWhere(overLimit, Tensor<T>.CreateDefault(new[] { limits.Length }, ops.FromDouble(double.NaN)), delta);
        }
        engine.TensorAddInPlace(accumulator, delta);
    }

    private static void WriteScalarFloatInto(IEngine eng, float value, Tensor<float> output)
    {
        if (output.IsContiguous && output._gpuBuffer is null && !output.HasPendingGpuData
            && output.GetCpuBackingForContiguousWrite(out int oOff) is { } oArr)
        {
            oArr[oOff] = value;
            output.IncrementVersion();
        }
        else
        {
            DirectGpuTensorEngine.CopyResultInto(eng, new Tensor<float>(new[] { value }, Array.Empty<int>()), output);
        }
    }

    private static void WriteScalarDoubleInto(IEngine eng, double value, Tensor<double> output)
    {
        if (output.IsContiguous && output._gpuBuffer is null && !output.HasPendingGpuData
            && output.GetCpuBackingForContiguousWrite(out int oOff) is { } oArr)
        {
            oArr[oOff] = value;
            output.IncrementVersion();
        }
        else
        {
            DirectGpuTensorEngine.CopyResultInto(eng, new Tensor<double>(new[] { value }, Array.Empty<int>()), output);
        }
    }

    private static void WriteArrayInto<T>(IEngine eng, T[] values, int[] shape, Tensor<T> destination)
    {
        if (destination.IsContiguous && destination._gpuBuffer is null && !destination.HasPendingGpuData
            && destination.GetCpuBackingForContiguousWrite(out int dOff) is { } dstArr)
        {
            Array.Copy(values, 0, dstArr, dOff, values.Length);
            destination.IncrementVersion();
        }
        else
        {
            DirectGpuTensorEngine.CopyResultInto(eng, new Tensor<T>(values, (int[])shape.Clone()), destination);
        }
    }

    // =====================================================================
    // Fused CPU float32 implementations (SIMD + ParallelForOrSerial)
    // =====================================================================

    internal sealed class FullDistillationFloatState : Compilation.ISignatureConfiguredState
    {
        public const int Stride = 6; // [maxS, logSumST, maxT, logSumTT, logSumS1, rowTotal]

        public FullDistillationFloatState(int rows, int cols, double temperature, double alpha, bool hasDenseTargets, Tensor<int>? targetIndices)
        {
            Rows = rows;
            Cols = cols;
            Temperature = temperature;
            Alpha = alpha;
            HasDenseTargets = hasDenseTargets;
            TargetIndices = targetIndices;
            RowStats = new float[checked(rows * Stride)];
        }

        public int Rows { get; private set; }
        public int Cols { get; private set; }
        public double Temperature { get; }
        public double Alpha { get; }
        public bool HasDenseTargets { get; }
        public Tensor<int>? TargetIndices { get; }

        // Rows, Cols and RowStats are rewritten from the live operands on every replay; only these are frozen.
        object?[] Compilation.ISignatureConfiguredState.SignatureConfiguration
            => new object?[] { Temperature, Alpha, HasDenseTargets, TargetIndices };
        public float[] RowStats { get; private set; }

        public void EnsureShape(int rows, int cols)
        {
            Rows = rows;
            Cols = cols;
            int needed = checked(rows * Stride);
            if (RowStats.Length < needed)
                RowStats = new float[needed];
        }
    }

    private Tensor<float> ExecuteFullDistillationCpuFloat(
        Tensor<float> studentLogits,
        Tensor<float> teacherLogits,
        Tensor<float>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols,
        double temperature,
        double alpha,
        Tensor<float>? componentAccumulator)
    {
        var state = new FullDistillationFloatState(rows, cols, temperature, alpha, trueTargets is not null, trueTargetIndices);

        if (GraphMode.IsActive)
        {
            if (GraphMode.Current is not { } scope || !scope.BindEngine(this))
                return DistillationKlCrossEntropyDecomposed(this, studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha, componentAccumulator);

            var refreshTargetIdx = trueTargetIndices is null ? null : CaptureIndexProducers(trueTargetIndices, "DistillationKlCrossEntropy");
            var operands = trueTargets is not null
                ? new List<Tensor<float>> { studentLogits, teacherLogits, trueTargets }
                : new List<Tensor<float>> { studentLogits, teacherLogits };
            int diffCount = operands.Count;
            DependOnIndexTensor(scope, trueTargetIndices, operands);
            var capturedOperands = operands.ToArray();

            return RecordDistillationLoss(scope, "DistillationKlCrossEntropy", capturedOperands, componentAccumulator, diffCount,
                (eng, output) =>
                {
                    refreshTargetIdx?.Invoke(eng);
                    var s = capturedOperands[0];
                    var t = capturedOperands[1];
                    var d = state.HasDenseTargets ? capturedOperands[2] : null;
                    int liveCols = s._shape[s.Rank - 1];
                    int liveRows = s.Length / liveCols;
                    state.EnsureShape(liveRows, liveCols);
                    if (state.TargetIndices is { } liveIdx)
                        ValidateHostTargetIndices(liveIdx, liveRows, liveCols);
                    var liveComps = CreateDistillationComponentRows(componentAccumulator, liveRows);
                    float loss = FullDistillationForwardFloat(s, t, d, state.TargetIndices, state, liveComps?.Values);
                    if (liveComps is { } liveBatch)
                        AddDistillationComponentRows(eng, liveBatch.Values, liveRows, liveBatch.Accumulator);
                    WriteScalarFloatInto(eng, loss, output);
                },
                FullDistillationBackwardFloat,
                new object[] { state });
        }

        if (DifferentiableOps.IsRecording<float>() && trueTargetIndices is not null)
        {
            state = new FullDistillationFloatState(
                rows, cols, temperature, alpha, trueTargets is not null,
                new Tensor<int>(trueTargetIndices.ToArray(), (int[])trueTargetIndices._shape.Clone()));
        }

        var comps = CreateDistillationComponentRows(componentAccumulator, rows);
        float lossVal = FullDistillationForwardFloat(studentLogits, teacherLogits, trueTargets, state.TargetIndices, state, comps?.Values);
        if (comps is { } batch)
            AddDistillationComponentRows(this, batch.Values, rows, batch.Accumulator);
        var result = new Tensor<float>(new[] { lossVal }, Array.Empty<int>());
        var tapeInputs = trueTargets is not null
            ? new[] { studentLogits, teacherLogits, trueTargets }
            : new[] { studentLogits, teacherLogits };
        DifferentiableOps.RecordIfActive("DistillationKlCrossEntropy", result, tapeInputs, FullDistillationBackwardFloat, new object[] { state });
        return result;
    }

    private static float FullDistillationForwardFloat(
        Tensor<float> studentLogits,
        Tensor<float> teacherLogits,
        Tensor<float>? trueTargets,
        Tensor<int>? targetIndices,
        FullDistillationFloatState state,
        float[]? comps = null)
    {
        var zs = ReadableBacking(studentLogits, out int zsOff);
        var zt = ReadableBacking(teacherLogits, out int ztOff);
        float[]? dense = null;
        int denseOff = 0;
        if (trueTargets is not null)
            dense = ReadableBacking(trueTargets, out denseOff);

        int[]? idxArr = null;
        int idxOff = 0;
        if (targetIndices is not null)
            idxArr = ReadableBacking(targetIndices, out idxOff);

        int rows = state.Rows;
        int cols = state.Cols;
        float temp = (float)state.Temperature;
        float invTemp = 1f / temp;
        float tempSq = temp * temp;
        bool hasLabels = (dense is not null || idxArr is not null) && state.Alpha > 0.0;
        float alpha = hasLabels ? (float)state.Alpha : 0f;
        float softWeight = hasLabels ? (float)(1.0 - state.Alpha) : 1f;
        var stats = state.RowStats;

        CpuParallelSettings.ParallelForOrSerial(0, rows, 8L * rows * cols, r =>
        {
            int so = zsOff + r * cols;
            int to = ztOff + r * cols;
            int stBase = r * FullDistillationFloatState.Stride;
            bool rowLabeled = comps is not null && hasLabels && (idxArr is null || (uint)idxArr[idxOff + r] < (uint)cols);

            float maxS = SimdRowMax(zs, so, cols);
            float maxT = SimdRowMax(zt, to, cols);
            if (float.IsNaN(maxS) || float.IsNaN(maxT) || float.IsPositiveInfinity(maxS) || float.IsNegativeInfinity(maxS)
                || float.IsPositiveInfinity(maxT) || float.IsNegativeInfinity(maxT))
            {
                stats[stBase] = float.NaN;
                stats[stBase + 1] = float.NaN;
                stats[stBase + 2] = float.NaN;
                stats[stBase + 3] = float.NaN;
                stats[stBase + 4] = float.NaN;
                stats[stBase + 5] = float.NaN;
                if (comps is not null)
                {
                    int cb = r * DistillationLossComponents.Count;
                    comps[cb + DistillationLossComponents.SoftKlTemperatureScaled] = float.NaN;
                    comps[cb + DistillationLossComponents.HardCrossEntropy] = rowLabeled ? float.NaN : 0;
                    comps[cb + DistillationLossComponents.TeacherEntropy] = float.NaN;
                    comps[cb + DistillationLossComponents.Top1Agreement] = float.NaN;
                    comps[cb + DistillationLossComponents.Rows] = 1f;
                    comps[cb + DistillationLossComponents.LabeledRows] = rowLabeled ? 1f : 0f;
                }
                return;
            }

            Span<float> rawST = stackalloc float[SimdExpTileSize];
            Span<float> rawTT = stackalloc float[SimdExpTileSize];
            Span<float> tileST = stackalloc float[SimdExpTileSize];
            Span<float> tileTT = stackalloc float[SimdExpTileSize];
            Span<float> tileS1 = stackalloc float[SimdExpTileSize];

            float sumST = 0f;
            float sumTT = 0f;
            float sumS1 = 0f;

            for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
            {
                int len = Math.Min(SimdExpTileSize, cols - c0);
                var rST = rawST.Slice(0, len);
                var rTT = rawTT.Slice(0, len);
                var sST = tileST.Slice(0, len);
                var sTT = tileTT.Slice(0, len);
                for (int i = 0; i < len; i++)
                {
                    rST[i] = (zs[so + c0 + i] - maxS) * invTemp;
                    rTT[i] = (zt[to + c0 + i] - maxT) * invTemp;
                }
                Simd.SimdKernels.Exp(rST, sST);
                Simd.SimdKernels.Exp(rTT, sTT);
                for (int i = 0; i < len; i++)
                {
                    if (rST[i] <= ExactFp32ExpZeroCutoff) sST[i] = 0f;
                    if (rTT[i] <= ExactFp32ExpZeroCutoff) sTT[i] = 0f;
                }
                sumST += SimdSpanSum(sST);
                sumTT += SimdSpanSum(sTT);

                if (hasLabels)
                {
                    var sS1 = tileS1.Slice(0, len);
                    for (int i = 0; i < len; i++)
                        rST[i] = zs[so + c0 + i] - maxS;
                    Simd.SimdKernels.Exp(rST, sS1);
                    for (int i = 0; i < len; i++)
                    {
                        if (rST[i] <= ExactFp32ExpZeroCutoff) sS1[i] = 0f;
                    }
                    sumS1 += SimdSpanSum(sS1);
                }
            }

            float logSumST = (float)Math.Log(sumST);
            float logSumTT = (float)Math.Log(sumTT);
            float logSumS1 = hasLabels ? (float)Math.Log(sumS1) : 0f;

            float entRow = 0f;
            float agreeRow = 0f;
            float klRow = 0f;
            float hardRow = 0f;
            int doff = denseOff + r * cols;

            for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
            {
                int len = Math.Min(SimdExpTileSize, cols - c0);
                var rTT = rawTT.Slice(0, len);
                var sTT = tileTT.Slice(0, len);
                for (int i = 0; i < len; i++)
                    rTT[i] = (zt[to + c0 + i] - maxT) * invTemp - logSumTT;
                Simd.SimdKernels.Exp(rTT, sTT);

                for (int i = 0; i < len; i++)
                {
                    float u = rTT[i];
                    float pT = u <= ExactFp32ExpZeroCutoff ? 0f : sTT[i];
                    if (comps is not null)
                    {
                        if (pT > 0f) entRow -= pT * u;
                        // Both maxima come from these logits, so >= includes exactly the tied maxima.
                        if (zs[so + c0 + i] >= maxS && zt[to + c0 + i] >= maxT) agreeRow = 1f;
                    }
                    if (pT > 0f)
                    {
                        float v = (zs[so + c0 + i] - maxS) * invTemp - logSumST;
                        klRow += pT * (u - v);
                    }
                    if (hasLabels && dense is not null)
                    {
                        float tv = dense[doff + c0 + i];
                        if (float.IsNaN(tv) || Math.Abs(tv) > 0f)
                            hardRow -= tv * ((zs[so + c0 + i] - maxS) - logSumS1);
                    }
                }
            }

            if (hasLabels && idxArr is not null)
            {
                int y = idxArr[idxOff + r];
                if (y >= 0 && y < cols)
                    hardRow = -((zs[so + y] - maxS) - logSumS1);
            }

            if (comps is not null)
            {
                int cb = r * DistillationLossComponents.Count;
                comps[cb + DistillationLossComponents.SoftKlTemperatureScaled] = klRow * tempSq;
                comps[cb + DistillationLossComponents.HardCrossEntropy] = hasLabels ? hardRow : 0f;
                comps[cb + DistillationLossComponents.TeacherEntropy] = entRow;
                comps[cb + DistillationLossComponents.Top1Agreement] = agreeRow;
                comps[cb + DistillationLossComponents.Rows] = 1f;
                comps[cb + DistillationLossComponents.LabeledRows] = rowLabeled ? 1f : 0f;
            }
            float rowTotal = softWeight * (klRow * tempSq) + alpha * hardRow;
            stats[stBase] = maxS;
            stats[stBase + 1] = logSumST;
            stats[stBase + 2] = maxT;
            stats[stBase + 3] = logSumTT;
            stats[stBase + 4] = logSumS1;
            stats[stBase + 5] = rowTotal;
        }, deterministicSafe: true);

        double total = 0.0;
        for (int r = 0; r < rows; r++)
            total += stats[r * FullDistillationFloatState.Stride + 5];
        return (float)(total / rows);
    }

    private static void FullDistillationBackwardFloat(
        Tensor<float> gradOutput,
        Tensor<float>[] inputs,
        Tensor<float> output,
        object[] savedState,
        IEngine engine,
        Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        var state = (FullDistillationFloatState)savedState[0];
        if (BackwardFunctions<float>.CreatesGraph
            && FullDistillationBackwardFloatCreateGraph(gradOutput, inputs, engine, grads, state))
        {
            return;
        }

        ExecuteFullDistillationBackwardFloat(gradOutput, inputs, engine, grads, state);
    }

    private static bool FullDistillationBackwardFloatCreateGraph(
        Tensor<float> gradOutput,
        Tensor<float>[] inputs,
        IEngine engine,
        Dictionary<Tensor<float>, Tensor<float>> grads,
        FullDistillationFloatState state)
    {
        var student = inputs[0];
        var teacher = inputs[1];
        var denseTargets = state.HasDenseTargets && inputs.Length > 2 ? inputs[2] : null;
        var diffInputs = denseTargets is not null
            ? new[] { student, teacher, denseTargets }
            : new[] { student, teacher };
        return BackwardFunctions<float>.TryCompositeBackward(
            gradOutput,
            diffInputs,
            engine,
            grads,
            e => DistillationKlCrossEntropyDecomposed(e, student, teacher, denseTargets, state.TargetIndices, state.Temperature, state.Alpha));
    }

    private static void ExecuteFullDistillationBackwardFloat(
        Tensor<float> gradOutput,
        Tensor<float>[] inputs,
        IEngine engine,
        Dictionary<Tensor<float>, Tensor<float>> grads,
        FullDistillationFloatState state)
    {
        var student = inputs[0];
        var teacher = inputs[1];
        var denseTargets = state.HasDenseTargets && inputs.Length > 2 ? inputs[2] : null;

        bool needStudent = DifferentiableOps.IsGradientRequired(student);
        bool needTeacher = DifferentiableOps.IsGradientRequired(teacher);
        bool needTargets = denseTargets is not null && state.Alpha > 0.0 && DifferentiableOps.IsGradientRequired(denseTargets);
        if (!needStudent && !needTeacher && !needTargets)
            return;

        var g = ReadableBacking(gradOutput, out int gOff);
        int rows = state.Rows;
        int cols = state.Cols;
        float upstream = g[gOff] / rows;
        float temp = (float)state.Temperature;
        float invTemp = 1f / temp;
        bool hasLabels = (denseTargets is not null || state.TargetIndices is not null) && state.Alpha > 0.0;
        float alpha = hasLabels ? (float)state.Alpha : 0f;
        float softWeight = hasLabels ? (float)(1.0 - state.Alpha) : 1f;

        var zs = ReadableBacking(student, out int zsOff);
        var zt = ReadableBacking(teacher, out int ztOff);
        float[]? dense = null;
        int denseOff = 0;
        if (denseTargets is not null)
            dense = ReadableBacking(denseTargets, out denseOff);

        int[]? idxArr = null;
        int idxOff = 0;
        if (state.TargetIndices is { } tIdx)
            idxArr = ReadableBacking(tIdx, out idxOff);

        bool distinctST = !ReferenceEquals(student, teacher)
            && (denseTargets is null || (!ReferenceEquals(student, denseTargets) && !ReferenceEquals(teacher, denseTargets)));
        var dS = GradTarget(needStudent, student, grads, engine, distinctST);
        var dT = GradTarget(needTeacher, teacher, grads, engine, distinctST);
        var dY = denseTargets is not null ? GradTarget(needTargets, denseTargets, grads, engine, distinctST) : default;
        if (distinctST)
        {
            if (dS.Array is not null && Overlap(dS, dT))
                dS = GradTarget(needStudent, student, grads, engine, distinct: false);
            if (denseTargets is not null && dY.Array is not null && (Overlap(dY, dS) || Overlap(dY, dT)))
                dY = GradTarget(needTargets, denseTargets, grads, engine, distinct: false);
        }

        var stats = state.RowStats;
        long workUnits = 6L * rows * cols;
        if (rows > 1 && workUnits >= ParallelRowWorkThreshold)
        {
            FullDistillationBackwardFloatParallel(
                rows, cols, zs, zsOff, zt, ztOff, dense, denseOff, idxArr, idxOff,
                stats, upstream, temp, invTemp, hasLabels, alpha, softWeight, dS, dT, dY);
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                FullDistillationBackwardFloatRow(
                    r, cols, zs, zsOff, zt, ztOff, dense, denseOff, idxArr, idxOff,
                    stats, upstream, temp, invTemp, hasLabels, alpha, softWeight, dS, dT, dY);
            }
        }

        dS.Commit(grads, student, engine);
        dT.Commit(grads, teacher, engine);
        if (denseTargets is not null)
            dY.Commit(grads, denseTargets, engine);
    }

    private static void FullDistillationBackwardFloatParallel(
        int rows,
        int cols,
        float[] zs,
        int zsOff,
        float[] zt,
        int ztOff,
        float[]? dense,
        int denseOff,
        int[]? idxArr,
        int idxOff,
        float[] stats,
        float upstream,
        float temp,
        float invTemp,
        bool hasLabels,
        float alpha,
        float softWeight,
        FusedGradTarget dS,
        FusedGradTarget dT,
        FusedGradTarget dY)
    {
        CpuParallelSettings.ParallelForOrSerial(0, rows, 6L * rows * cols, r =>
            FullDistillationBackwardFloatRow(
                r, cols, zs, zsOff, zt, ztOff, dense, denseOff, idxArr, idxOff,
                stats, upstream, temp, invTemp, hasLabels, alpha, softWeight, dS, dT, dY),
            deterministicSafe: true);
    }

    private static void FullDistillationBackwardFloatRow(
        int r,
        int cols,
        float[] zs,
        int zsOff,
        float[] zt,
        int ztOff,
        float[]? dense,
        int denseOff,
        int[]? idxArr,
        int idxOff,
        float[] stats,
        float upstream,
        float temp,
        float invTemp,
        bool hasLabels,
        float alpha,
        float softWeight,
        FusedGradTarget dS,
        FusedGradTarget dT,
        FusedGradTarget dY)
    {
        int so = zsOff + r * cols;
        int to = ztOff + r * cols;
        int stBase = r * FullDistillationFloatState.Stride;
        float maxS = stats[stBase];
        float logSumST = stats[stBase + 1];
        float maxT = stats[stBase + 2];
        float logSumTT = stats[stBase + 3];
        float logSumS1 = stats[stBase + 4];

        if (float.IsNaN(maxS) || float.IsNaN(maxT) || float.IsNaN(upstream))
        {
            if (dS.Array is { } dsNan)
            {
                int o = dS.Offset + r * cols;
                for (int c = 0; c < cols; c++) dsNan[o + c] = float.NaN;
            }
            if (dT.Array is { } dtNan)
            {
                int o = dT.Offset + r * cols;
                for (int c = 0; c < cols; c++) dtNan[o + c] = float.NaN;
            }
            if (dY.Array is { } dyNan)
            {
                int o = dY.Offset + r * cols;
                for (int c = 0; c < cols; c++) dyNan[o + c] = float.NaN;
            }
            return;
        }

        float rowTargetSum = 0f;
        if (hasLabels && dense is not null && dS.Array is not null)
        {
            int doff = denseOff + r * cols;
            for (int c = 0; c < cols; c++)
                rowTargetSum += dense[doff + c];
        }

        Span<float> rawTile = stackalloc float[SimdExpTileSize];
        Span<float> pSTTile = stackalloc float[SimdExpTileSize];
        Span<float> pTTTile = stackalloc float[SimdExpTileSize];
        Span<float> pS1Tile = stackalloc float[SimdExpTileSize];

        float rowKl = 0f;
        if (dT.Array is not null)
        {
            for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
            {
                int len = Math.Min(SimdExpTileSize, cols - c0);
                var raw = rawTile.Slice(0, len);
                var s = pTTTile.Slice(0, len);
                for (int i = 0; i < len; i++)
                    raw[i] = (zt[to + c0 + i] - maxT) * invTemp - logSumTT;
                Simd.SimdKernels.Exp(raw, s);
                for (int i = 0; i < len; i++)
                {
                    float u = raw[i];
                    float pT = u <= ExactFp32ExpZeroCutoff ? 0f : s[i];
                    if (pT > 0f)
                    {
                        float v = (zs[so + c0 + i] - maxS) * invTemp - logSumST;
                        rowKl += pT * (u - v);
                    }
                }
            }
        }

        int validIdx = -1;
        if (hasLabels && idxArr is not null)
        {
            int y = idxArr[idxOff + r];
            if (y >= 0 && y < cols) validIdx = y;
        }

        float softScale = upstream * softWeight * temp;
        float hardScale = upstream * alpha;

        for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
        {
            int len = Math.Min(SimdExpTileSize, cols - c0);
            var raw = rawTile.Slice(0, len);
            var sTT = pTTTile.Slice(0, len);
            for (int i = 0; i < len; i++)
                raw[i] = (zt[to + c0 + i] - maxT) * invTemp - logSumTT;
            Simd.SimdKernels.Exp(raw, sTT);
            for (int i = 0; i < len; i++)
            {
                if (raw[i] <= ExactFp32ExpZeroCutoff) sTT[i] = 0f;
            }

            if (dS.Array is { } dsArr)
            {
                var sST = pSTTile.Slice(0, len);
                for (int i = 0; i < len; i++)
                    raw[i] = (zs[so + c0 + i] - maxS) * invTemp - logSumST;
                Simd.SimdKernels.Exp(raw, sST);
                for (int i = 0; i < len; i++)
                {
                    if (raw[i] <= ExactFp32ExpZeroCutoff) sST[i] = 0f;
                }

                var sS1 = pS1Tile.Slice(0, len);
                if (hasLabels && (dense is not null || validIdx >= 0))
                {
                    for (int i = 0; i < len; i++)
                        raw[i] = (zs[so + c0 + i] - maxS) - logSumS1;
                    Simd.SimdKernels.Exp(raw, sS1);
                    for (int i = 0; i < len; i++)
                    {
                        if (raw[i] <= ExactFp32ExpZeroCutoff) sS1[i] = 0f;
                    }
                }

                int outOff = dS.Offset + r * cols + c0;
                int doff = denseOff + r * cols + c0;
                for (int i = 0; i < len; i++)
                {
                    float gradVal = softScale * (sST[i] - sTT[i]);
                    if (hasLabels)
                    {
                        if (dense is not null)
                            gradVal += hardScale * (rowTargetSum * sS1[i] - dense[doff + i]);
                        else if (validIdx >= 0)
                            gradVal += hardScale * (sS1[i] - ((c0 + i == validIdx) ? 1f : 0f));
                    }
                    dsArr[outOff + i] = dS.Overwrite ? gradVal : dsArr[outOff + i] + gradVal;
                }
            }

            if (dT.Array is { } dtArr)
            {
                int outOff = dT.Offset + r * cols + c0;
                for (int i = 0; i < len; i++)
                {
                    float pT = sTT[i];
                    float gradVal = 0f;
                    if (pT > 0f)
                    {
                        float u = (zt[to + c0 + i] - maxT) * invTemp - logSumTT;
                        float v = (zs[so + c0 + i] - maxS) * invTemp - logSumST;
                        gradVal = softScale * pT * ((u - v) - rowKl);
                    }
                    dtArr[outOff + i] = dT.Overwrite ? gradVal : dtArr[outOff + i] + gradVal;
                }
            }

            if (dY.Array is { } dyArr)
            {
                int outOff = dY.Offset + r * cols + c0;
                for (int i = 0; i < len; i++)
                {
                    float gradVal = -hardScale * ((zs[so + c0 + i] - maxS) - logSumS1);
                    dyArr[outOff + i] = dY.Overwrite ? gradVal : dyArr[outOff + i] + gradVal;
                }
            }
        }
    }

    // =====================================================================
    // Sparse Top-K + Tail-Bucket CPU float32 implementation
    // =====================================================================

    internal sealed class SparseDistillationFloatState : Compilation.ISignatureConfiguredState
    {
        public const int Stride = 7; // [maxS, logSumST, logSumS1, mTeacher, qTail, logSTail, rowTotal]

        public SparseDistillationFloatState(
            int rows,
            int cols,
            int k,
            double temperature,
            double alpha,
            bool hasDenseTargets,
            Tensor<int> topIndices,
            Tensor<int>? targetIndices)
        {
            Rows = rows;
            Cols = cols;
            K = k;
            Temperature = temperature;
            Alpha = alpha;
            HasDenseTargets = hasDenseTargets;
            TopIndices = topIndices;
            TargetIndices = targetIndices;
            RowStats = new float[checked(rows * Stride)];
        }

        public int Rows { get; private set; }
        public int Cols { get; private set; }
        public int K { get; private set; }
        public double Temperature { get; }
        public double Alpha { get; }
        public bool HasDenseTargets { get; }
        public Tensor<int> TopIndices { get; }
        public Tensor<int>? TargetIndices { get; }

        // Rows, Cols and RowStats are rewritten from the live operands on every replay; only these are frozen.
        object?[] Compilation.ISignatureConfiguredState.SignatureConfiguration
            => new object?[] { Temperature, Alpha, HasDenseTargets, K, TopIndices, TargetIndices };
        public float[] RowStats { get; private set; }

        public void EnsureShape(int rows, int cols, int k)
        {
            Rows = rows;
            Cols = cols;
            K = k;
            int needed = checked(rows * Stride);
            if (RowStats.Length < needed)
                RowStats = new float[needed];
        }
    }

    private Tensor<float> ExecuteSparseDistillationCpuFloat(
        Tensor<float> studentLogits,
        Tensor<float> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<float>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols,
        int k,
        double temperature,
        double alpha,
        Tensor<float>? componentAccumulator)
    {
        var state = new SparseDistillationFloatState(rows, cols, k, temperature, alpha, trueTargets is not null, teacherTopIndices, trueTargetIndices);

        if (GraphMode.IsActive)
        {
            if (GraphMode.Current is not { } scope || !scope.BindEngine(this))
            {
                return SparseTopKTailDistillationLossDecomposed(
                    this, studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha, componentAccumulator);
            }

            var refreshTopIdx = CaptureIndexProducers(teacherTopIndices, "SparseTopKTailDistillationLoss");
            var refreshTgtIdx = trueTargetIndices is null ? null : CaptureIndexProducers(trueTargetIndices, "SparseTopKTailDistillationLoss");
            var operands = trueTargets is not null
                ? new List<Tensor<float>> { studentLogits, teacherTopProbs, trueTargets }
                : new List<Tensor<float>> { studentLogits, teacherTopProbs };
            int diffCount = operands.Count;
            DependOnIndexTensor(scope, teacherTopIndices, operands);
            DependOnIndexTensor(scope, trueTargetIndices, operands);
            var capturedOperands = operands.ToArray();

            return RecordDistillationLoss(scope, "SparseTopKTailDistillationLoss", capturedOperands, componentAccumulator, diffCount,
                (eng, output) =>
                {
                    refreshTopIdx?.Invoke(eng);
                    refreshTgtIdx?.Invoke(eng);
                    var s = capturedOperands[0];
                    var q = capturedOperands[1];
                    var d = state.HasDenseTargets ? capturedOperands[2] : null;
                    int liveCols = s._shape[s.Rank - 1];
                    int liveRows = s.Length / liveCols;
                    int liveK = q._shape[q.Rank - 1];
                    state.EnsureShape(liveRows, liveCols, liveK);
                    ValidateHostSparseTopIndices(state.TopIndices, liveRows, liveCols, liveK);
                    if (state.TargetIndices is { } liveIdx)
                        ValidateHostTargetIndices(liveIdx, liveRows, liveCols);
                    var liveComps = CreateDistillationComponentRows(componentAccumulator, liveRows);
                    float loss = SparseDistillationForwardFloat(s, q, state.TopIndices, d, state.TargetIndices, state, liveComps?.Values);
                    if (liveComps is { } liveBatch)
                        AddDistillationComponentRows(eng, liveBatch.Values, liveRows, liveBatch.Accumulator);
                    WriteScalarFloatInto(eng, loss, output);
                },
                SparseDistillationBackwardFloat,
                new object[] { state });
        }

        if (DifferentiableOps.IsRecording<float>())
        {
            var snapTop = new Tensor<int>(teacherTopIndices.ToArray(), (int[])teacherTopIndices._shape.Clone());
            var snapTgt = trueTargetIndices is null ? null : new Tensor<int>(trueTargetIndices.ToArray(), (int[])trueTargetIndices._shape.Clone());
            state = new SparseDistillationFloatState(rows, cols, k, temperature, alpha, trueTargets is not null, snapTop, snapTgt);
        }

        var comps = CreateDistillationComponentRows(componentAccumulator, rows);
        float lossVal = SparseDistillationForwardFloat(studentLogits, teacherTopProbs, state.TopIndices, trueTargets, state.TargetIndices, state, comps?.Values);
        if (comps is { } batch)
            AddDistillationComponentRows(this, batch.Values, rows, batch.Accumulator);
        var result = new Tensor<float>(new[] { lossVal }, Array.Empty<int>());
        var tapeInputs = trueTargets is not null
            ? new[] { studentLogits, teacherTopProbs, trueTargets }
            : new[] { studentLogits, teacherTopProbs };
        DifferentiableOps.RecordIfActive("SparseTopKTailDistillationLoss", result, tapeInputs, SparseDistillationBackwardFloat, new object[] { state });
        return result;
    }

    private static float SparseDistillationForwardFloat(
        Tensor<float> studentLogits,
        Tensor<float> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<float>? trueTargets,
        Tensor<int>? targetIndices,
        SparseDistillationFloatState state,
        float[]? comps = null)
    {
        var zs = ReadableBacking(studentLogits, out int zsOff);
        var qTop = ReadableBacking(teacherTopProbs, out int qOff);
        var topIdx = ReadableBacking(teacherTopIndices, out int topOff);

        float[]? dense = null;
        int denseOff = 0;
        if (trueTargets is not null)
            dense = ReadableBacking(trueTargets, out denseOff);

        int[]? tgtIdx = null;
        int tgtOff = 0;
        if (targetIndices is not null)
            tgtIdx = ReadableBacking(targetIndices, out tgtOff);

        int rows = state.Rows;
        int cols = state.Cols;
        int k = state.K;
        float temp = (float)state.Temperature;
        float invTemp = 1f / temp;
        float tempSq = temp * temp;
        bool hasLabels = (dense is not null || tgtIdx is not null) && state.Alpha > 0.0;
        float alpha = hasLabels ? (float)state.Alpha : 0f;
        float softWeight = hasLabels ? (float)(1.0 - state.Alpha) : 1f;
        var stats = state.RowStats;

        CpuParallelSettings.ParallelForOrSerial(0, rows, 4L * rows * (cols + k), r =>
        {
            int so = zsOff + r * cols;
            int qo = qOff + r * k;
            int io = topOff + r * k;
            int stBase = r * SparseDistillationFloatState.Stride;
            bool rowLabeled = comps is not null && hasLabels && (tgtIdx is null || (uint)tgtIdx[tgtOff + r] < (uint)cols);

            float maxS = SimdRowMax(zs, so, cols);
            if (float.IsNaN(maxS) || float.IsPositiveInfinity(maxS) || float.IsNegativeInfinity(maxS))
            {
                for (int sIdx = 0; sIdx < SparseDistillationFloatState.Stride; sIdx++)
                    stats[stBase + sIdx] = float.NaN;
                if (comps is not null)
                {
                    int cb = r * DistillationLossComponents.Count;
                    comps[cb + DistillationLossComponents.SoftKlTemperatureScaled] = float.NaN;
                    comps[cb + DistillationLossComponents.HardCrossEntropy] = rowLabeled ? float.NaN : 0;
                    comps[cb + DistillationLossComponents.TeacherEntropy] = float.NaN;
                    comps[cb + DistillationLossComponents.Top1Agreement] = float.NaN;
                    comps[cb + DistillationLossComponents.Rows] = 1f;
                    comps[cb + DistillationLossComponents.LabeledRows] = rowLabeled ? 1f : 0f;
                }
                return;
            }

            Span<float> rawST = stackalloc float[SimdExpTileSize];
            Span<float> tileST = stackalloc float[SimdExpTileSize];
            Span<float> tileS1 = stackalloc float[SimdExpTileSize];
            float sumST = 0f;
            float sumS1 = 0f;

            for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
            {
                int len = Math.Min(SimdExpTileSize, cols - c0);
                var rST = rawST.Slice(0, len);
                var sST = tileST.Slice(0, len);
                for (int i = 0; i < len; i++)
                    rST[i] = (zs[so + c0 + i] - maxS) * invTemp;
                Simd.SimdKernels.Exp(rST, sST);
                for (int i = 0; i < len; i++)
                {
                    if (rST[i] <= ExactFp32ExpZeroCutoff) sST[i] = 0f;
                }
                sumST += SimdSpanSum(sST);

                if (hasLabels)
                {
                    var sS1 = tileS1.Slice(0, len);
                    for (int i = 0; i < len; i++)
                        rST[i] = zs[so + c0 + i] - maxS;
                    Simd.SimdKernels.Exp(rST, sS1);
                    for (int i = 0; i < len; i++)
                    {
                        if (rST[i] <= ExactFp32ExpZeroCutoff) sS1[i] = 0f;
                    }
                    sumS1 += SimdSpanSum(sS1);
                }
            }

            float logSumST = (float)Math.Log(sumST);
            float logSumS1 = hasLabels ? (float)Math.Log(sumS1) : 0f;

            float entRow = 0f;
            float mTeacher = 0f;
            float sTop = 0f;
            float sumTopKl = 0f;
            for (int j = 0; j < k; j++)
            {
                int idx = topIdx[io + j];
                float q = qTop[qo + j];
                float stuLog = (zs[so + idx] - maxS) * invTemp - logSumST;
                mTeacher += q;
                sTop += (float)Math.Exp(stuLog);
                if (float.IsNaN(q))
                    sumTopKl = float.NaN;
                else if (q > 0f)
                    sumTopKl += q * ((float)Math.Log(q) - stuLog);
                if (comps is not null && (q > 0f || float.IsNaN(q))) entRow -= q * (float)Math.Log(q);
            }

            float qTail = 0f;
            float logSTail = float.NegativeInfinity;
            float rowKl = sumTopKl;

            if (k < cols)
            {
                qTail = float.IsNaN(mTeacher) ? float.NaN : Math.Max(0f, 1f - mTeacher);
                float fastTail = 1f - sTop;
                logSTail = fastTail > SparseTailFastThresholdFloat
                    ? (float)Math.Log(fastTail)
                    : ComputeExactTailLseFloat(zs, so, cols, topIdx, io, k, maxS, invTemp, logSumST);

                if (float.IsNaN(qTail))
                    rowKl = float.NaN;
                else if (qTail > 0f)
                    rowKl += qTail * ((float)Math.Log(qTail) - logSTail);
                if (comps is not null && qTail > 0f) entRow -= qTail * (float)Math.Log(qTail);
            }

            float hardRow = 0f;
            if (hasLabels)
            {
                if (dense is not null)
                {
                    int doff = denseOff + r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        float tv = dense[doff + c];
                        if (float.IsNaN(tv) || Math.Abs(tv) > 0f)
                            hardRow -= tv * ((zs[so + c] - maxS) - logSumS1);
                    }
                }
                else if (tgtIdx is not null)
                {
                    int y = tgtIdx[tgtOff + r];
                    if (y >= 0 && y < cols)
                        hardRow = -((zs[so + y] - maxS) - logSumS1);
                }
            }

            float agreeRow = 0f;
            if (comps is not null)
            {
                int topJ = -1;
                float topQ = 0f;
                for (int j = 0; j < k; j++)
                {
                    int idx = topIdx[io + j];
                    float q = qTop[qo + j];
                    if (idx >= 0 && idx < cols && (topJ < 0 || q > topQ)) { topJ = idx; topQ = q; }
                }
                if (topJ >= 0 && zs[so + topJ] >= maxS) agreeRow = 1f;
            }
            if (comps is not null)
            {
                int cb = r * DistillationLossComponents.Count;
                comps[cb + DistillationLossComponents.SoftKlTemperatureScaled] = rowKl * tempSq;
                comps[cb + DistillationLossComponents.HardCrossEntropy] = hasLabels ? hardRow : 0f;
                comps[cb + DistillationLossComponents.TeacherEntropy] = entRow;
                comps[cb + DistillationLossComponents.Top1Agreement] = agreeRow;
                comps[cb + DistillationLossComponents.Rows] = 1f;
                comps[cb + DistillationLossComponents.LabeledRows] = rowLabeled ? 1f : 0f;
            }
            float rowTotal = softWeight * (rowKl * tempSq) + alpha * hardRow;
            stats[stBase] = maxS;
            stats[stBase + 1] = logSumST;
            stats[stBase + 2] = logSumS1;
            stats[stBase + 3] = mTeacher;
            stats[stBase + 4] = qTail;
            stats[stBase + 5] = logSTail;
            stats[stBase + 6] = rowTotal;
        }, deterministicSafe: true);

        double total = 0.0;
        for (int r = 0; r < rows; r++)
            total += stats[r * SparseDistillationFloatState.Stride + 6];
        return (float)(total / rows);
    }

    private static float ComputeExactTailLseFloat(
        float[] zs, int so, int cols, int[] topIdx, int io, int k, float maxS, float invTemp, float logSumST)
    {
        byte[] rentedMask = ArrayPool<byte>.Shared.Rent(cols);
        try
        {
            Array.Clear(rentedMask, 0, cols);
            for (int j = 0; j < k; j++)
            {
                int idx = topIdx[io + j];
                if ((uint)idx < (uint)cols)
                    rentedMask[idx] = 1;
            }

            float maxTailLog = float.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                if (rentedMask[c] != 0) continue;
                float l = (zs[so + c] - maxS) * invTemp - logSumST;
                if (float.IsNaN(l)) return float.NaN;
                if (l > maxTailLog) maxTailLog = l;
            }

            if (float.IsNegativeInfinity(maxTailLog))
                return float.NegativeInfinity;

            double sumTailExp = 0.0;
            for (int c = 0; c < cols; c++)
            {
                if (rentedMask[c] != 0) continue;
                float l = (zs[so + c] - maxS) * invTemp - logSumST;
                sumTailExp += Math.Exp(l - maxTailLog);
            }
            return maxTailLog + (float)Math.Log(sumTailExp);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rentedMask);
        }
    }

    private static void SparseDistillationBackwardFloat(
        Tensor<float> gradOutput,
        Tensor<float>[] inputs,
        Tensor<float> output,
        object[] savedState,
        IEngine engine,
        Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        var state = (SparseDistillationFloatState)savedState[0];
        if (BackwardFunctions<float>.CreatesGraph
            && SparseDistillationBackwardFloatCreateGraph(gradOutput, inputs, engine, grads, state))
        {
            return;
        }

        ExecuteSparseDistillationBackwardFloat(gradOutput, inputs, engine, grads, state);
    }

    private static bool SparseDistillationBackwardFloatCreateGraph(
        Tensor<float> gradOutput,
        Tensor<float>[] inputs,
        IEngine engine,
        Dictionary<Tensor<float>, Tensor<float>> grads,
        SparseDistillationFloatState state)
    {
        var student = inputs[0];
        var topProbs = inputs[1];
        var denseTargets = state.HasDenseTargets && inputs.Length > 2 ? inputs[2] : null;
        var diffInputs = denseTargets is not null
            ? new[] { student, topProbs, denseTargets }
            : new[] { student, topProbs };
        return BackwardFunctions<float>.TryCompositeBackward(
            gradOutput,
            diffInputs,
            engine,
            grads,
            e => SparseTopKTailDistillationLossDecomposed(
                e, student, topProbs, state.TopIndices, denseTargets, state.TargetIndices, state.Temperature, state.Alpha));
    }

    private static void ExecuteSparseDistillationBackwardFloat(
        Tensor<float> gradOutput,
        Tensor<float>[] inputs,
        IEngine engine,
        Dictionary<Tensor<float>, Tensor<float>> grads,
        SparseDistillationFloatState state)
    {
        var student = inputs[0];
        var topProbs = inputs[1];
        var denseTargets = state.HasDenseTargets && inputs.Length > 2 ? inputs[2] : null;

        bool needStudent = DifferentiableOps.IsGradientRequired(student);
        bool needTopProbs = DifferentiableOps.IsGradientRequired(topProbs);
        bool needTargets = denseTargets is not null && state.Alpha > 0.0 && DifferentiableOps.IsGradientRequired(denseTargets);
        if (!needStudent && !needTopProbs && !needTargets)
            return;

        var topIdx = ReadableBacking(state.TopIndices, out int topOff);
        var g = ReadableBacking(gradOutput, out int gOff);
        int rows = state.Rows;
        int cols = state.Cols;
        int k = state.K;
        float upstream = g[gOff] / rows;
        float temp = (float)state.Temperature;
        float invTemp = 1f / temp;
        float tempSq = temp * temp;
        bool hasLabels = (denseTargets is not null || state.TargetIndices is not null) && state.Alpha > 0.0;
        float alpha = hasLabels ? (float)state.Alpha : 0f;
        float softWeight = hasLabels ? (float)(1.0 - state.Alpha) : 1f;

        var zs = ReadableBacking(student, out int zsOff);
        var qTop = ReadableBacking(topProbs, out int qOff);
        float[]? dense = null;
        int denseOff = 0;
        if (denseTargets is not null)
            dense = ReadableBacking(denseTargets, out denseOff);

        int[]? tgtIdx = null;
        int tgtOff = 0;
        if (state.TargetIndices is { } tIdx)
            tgtIdx = ReadableBacking(tIdx, out tgtOff);

        bool distinct = !ReferenceEquals(student, topProbs)
            && (denseTargets is null || (!ReferenceEquals(student, denseTargets) && !ReferenceEquals(topProbs, denseTargets)));
        var dS = GradTarget(needStudent, student, grads, engine, distinct);
        var dQ = GradTarget(needTopProbs, topProbs, grads, engine, distinct);
        var dY = denseTargets is not null ? GradTarget(needTargets, denseTargets, grads, engine, distinct) : default;
        if (distinct)
        {
            if (dS.Array is not null && Overlap(dS, dQ))
                dS = GradTarget(needStudent, student, grads, engine, distinct: false);
            if (denseTargets is not null && dY.Array is not null && (Overlap(dY, dS) || Overlap(dY, dQ)))
                dY = GradTarget(needTargets, denseTargets, grads, engine, distinct: false);
        }

        var stats = state.RowStats;
        long workUnits = 4L * rows * (cols + k);
        if (rows > 1 && workUnits >= ParallelRowWorkThreshold)
        {
            SparseDistillationBackwardFloatParallel(
                rows, cols, k, zs, zsOff, qTop, qOff, topIdx, topOff, dense, denseOff, tgtIdx, tgtOff,
                stats, upstream, temp, invTemp, tempSq, hasLabels, alpha, softWeight, dS, dQ, dY);
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                SparseDistillationBackwardFloatRow(
                    r, cols, k, zs, zsOff, qTop, qOff, topIdx, topOff, dense, denseOff, tgtIdx, tgtOff,
                    stats, upstream, temp, invTemp, tempSq, hasLabels, alpha, softWeight, dS, dQ, dY);
            }
        }

        dS.Commit(grads, student, engine);
        dQ.Commit(grads, topProbs, engine);
        if (denseTargets is not null)
            dY.Commit(grads, denseTargets, engine);
    }

    private static void SparseDistillationBackwardFloatParallel(
        int rows,
        int cols,
        int k,
        float[] zs,
        int zsOff,
        float[] qTop,
        int qOff,
        int[] topIdx,
        int topOff,
        float[]? dense,
        int denseOff,
        int[]? tgtIdx,
        int tgtOff,
        float[] stats,
        float upstream,
        float temp,
        float invTemp,
        float tempSq,
        bool hasLabels,
        float alpha,
        float softWeight,
        FusedGradTarget dS,
        FusedGradTarget dQ,
        FusedGradTarget dY)
    {
        CpuParallelSettings.ParallelForOrSerial(0, rows, 4L * rows * (cols + k), r =>
            SparseDistillationBackwardFloatRow(
                r, cols, k, zs, zsOff, qTop, qOff, topIdx, topOff, dense, denseOff, tgtIdx, tgtOff,
                stats, upstream, temp, invTemp, tempSq, hasLabels, alpha, softWeight, dS, dQ, dY),
            deterministicSafe: true);
    }

    private static void SparseDistillationBackwardFloatRow(
        int r,
        int cols,
        int k,
        float[] zs,
        int zsOff,
        float[] qTop,
        int qOff,
        int[] topIdx,
        int topOff,
        float[]? dense,
        int denseOff,
        int[]? tgtIdx,
        int tgtOff,
        float[] stats,
        float upstream,
        float temp,
        float invTemp,
        float tempSq,
        bool hasLabels,
        float alpha,
        float softWeight,
        FusedGradTarget dS,
        FusedGradTarget dQ,
        FusedGradTarget dY)
    {
        int so = zsOff + r * cols;
        int qo = qOff + r * k;
        int io = topOff + r * k;
        int stBase = r * SparseDistillationFloatState.Stride;
        float maxS = stats[stBase];
        float logSumST = stats[stBase + 1];
        float logSumS1 = stats[stBase + 2];
        float mTeacher = stats[stBase + 3];
        float qTail = stats[stBase + 4];
        float logSTail = stats[stBase + 5];

        if (float.IsNaN(maxS) || float.IsNaN(mTeacher) || float.IsNaN(upstream))
        {
            if (dS.Array is { } dsNan)
            {
                int o = dS.Offset + r * cols;
                for (int c = 0; c < cols; c++) dsNan[o + c] = float.NaN;
            }
            if (dQ.Array is { } dqNan)
            {
                int o = dQ.Offset + r * k;
                for (int j = 0; j < k; j++) dqNan[o + j] = float.NaN;
            }
            if (dY.Array is { } dyNan)
            {
                int o = dY.Offset + r * cols;
                for (int c = 0; c < cols; c++) dyNan[o + c] = float.NaN;
            }
            return;
        }

        float totalMass = k == cols ? mTeacher : mTeacher + qTail;
        float softScale = upstream * softWeight * temp;
        float hardScale = upstream * alpha;

        int validIdx = -1;
        if (hasLabels && tgtIdx is not null)
        {
            int y = tgtIdx[tgtOff + r];
            if (y >= 0 && y < cols) validIdx = y;
        }

        float rowTargetSum = 0f;
        if (hasLabels && dense is not null && dS.Array is not null)
        {
            int doff = denseOff + r * cols;
            for (int c = 0; c < cols; c++)
                rowTargetSum += dense[doff + c];
        }

        if (dS.Array is { } dsArr)
        {
            int dsRowOff = dS.Offset + r * cols;
            float[]? rentedPrev = null;
            Span<float> prevTop = k <= 256
                ? stackalloc float[k]
                : (rentedPrev = ArrayPool<float>.Shared.Rent(k)).AsSpan(0, k);

            try
            {
                if (!dS.Overwrite)
                {
                    for (int j = 0; j < k; j++)
                        prevTop[j] = dsArr[dsRowOff + topIdx[io + j]];
                }
                else
                {
                    prevTop.Clear();
                }

                Span<float> rawTile = stackalloc float[SimdExpTileSize];
                Span<float> pSTTile = stackalloc float[SimdExpTileSize];
                Span<float> pS1Tile = stackalloc float[SimdExpTileSize];
                bool activeTail = k < cols && qTail > 0f && !float.IsNegativeInfinity(logSTail);

                for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
                {
                    int len = Math.Min(SimdExpTileSize, cols - c0);
                    var raw = rawTile.Slice(0, len);
                    var sST = pSTTile.Slice(0, len);
                    for (int i = 0; i < len; i++)
                        raw[i] = (zs[so + c0 + i] - maxS) * invTemp - logSumST;
                    Simd.SimdKernels.Exp(raw, sST);
                    for (int i = 0; i < len; i++)
                    {
                        if (raw[i] <= ExactFp32ExpZeroCutoff) sST[i] = 0f;
                    }

                    var sS1 = pS1Tile.Slice(0, len);
                    if (hasLabels && (dense is not null || validIdx >= 0))
                    {
                        for (int i = 0; i < len; i++)
                            raw[i] = (zs[so + c0 + i] - maxS) - logSumS1;
                        Simd.SimdKernels.Exp(raw, sS1);
                        for (int i = 0; i < len; i++)
                        {
                            if (raw[i] <= ExactFp32ExpZeroCutoff) sS1[i] = 0f;
                        }
                    }

                    int doff = denseOff + r * cols + c0;
                    for (int i = 0; i < len; i++)
                    {
                        float tailTarget = 0f;
                        if (activeTail)
                        {
                            float l = (zs[so + c0 + i] - maxS) * invTemp - logSumST;
                            float diff = Math.Min(l - logSTail, 2f);
                            tailTarget = qTail * (float)Math.Exp(diff);
                        }

                        float gradVal = softScale * (totalMass * sST[i] - tailTarget);
                        if (hasLabels)
                        {
                            if (dense is not null)
                                gradVal += hardScale * (rowTargetSum * sS1[i] - dense[doff + i]);
                            else if (validIdx >= 0)
                                gradVal += hardScale * (sS1[i] - ((c0 + i == validIdx) ? 1f : 0f));
                        }
                        dsArr[dsRowOff + c0 + i] = dS.Overwrite ? gradVal : dsArr[dsRowOff + c0 + i] + gradVal;
                    }
                }

                for (int j = 0; j < k; j++)
                {
                    int c = topIdx[io + j];
                    float pST = (float)Math.Exp((zs[so + c] - maxS) * invTemp - logSumST);
                    float gradVal = softScale * (totalMass * pST - qTop[qo + j]);
                    if (hasLabels)
                    {
                        float pS1 = (float)Math.Exp((zs[so + c] - maxS) - logSumS1);
                        if (dense is not null)
                            gradVal += hardScale * (rowTargetSum * pS1 - dense[denseOff + r * cols + c]);
                        else if (validIdx >= 0)
                            gradVal += hardScale * (pS1 - ((c == validIdx) ? 1f : 0f));
                    }
                    dsArr[dsRowOff + c] = prevTop[j] + gradVal;
                }
            }
            finally
            {
                if (rentedPrev is not null)
                    ArrayPool<float>.Shared.Return(rentedPrev);
            }
        }

        if (dQ.Array is { } dqArr)
        {
            int dqRowOff = dQ.Offset + r * k;
            float qScale = upstream * softWeight * tempSq;
            bool hasActiveTailDerivative = k < cols && mTeacher < 1f && qTail > 0f;
            float tailTerm = hasActiveTailDerivative ? ((float)Math.Log(qTail) + 1f - logSTail) : 0f;
            for (int j = 0; j < k; j++)
            {
                int c = topIdx[io + j];
                float q = qTop[qo + j];
                float stuLog = (zs[so + c] - maxS) * invTemp - logSumST;
                float dTop = q > 0f ? ((float)Math.Log(q) + 1f - stuLog) : 0f;
                float gradVal = qScale * (dTop - tailTerm);
                dqArr[dqRowOff + j] = dQ.Overwrite ? gradVal : dqArr[dqRowOff + j] + gradVal;
            }
        }

        if (dY.Array is { } dyArr)
        {
            int dyRowOff = dY.Offset + r * cols;
            for (int c = 0; c < cols; c++)
            {
                float gradVal = -hardScale * ((zs[so + c] - maxS) - logSumS1);
                dyArr[dyRowOff + c] = dY.Overwrite ? gradVal : dyArr[dyRowOff + c] + gradVal;
            }
        }
    }

    // =====================================================================
    // Fused CPU float32 TemperatureSoftmaxTopK
    // =====================================================================

    private (Tensor<float> TopProbs, Tensor<int> TopIndices) ExecuteTemperatureSoftmaxTopKCpuFloat(
        Tensor<float> logits,
        int rows,
        int cols,
        int k,
        double temperature,
        int[] outShape)
    {
        if (GraphMode.IsActive)
        {
            if (GraphMode.Current is not { } scope || !scope.BindEngine(this))
                return TemperatureSoftmaxTopKDecomposed(this, logits, temperature, k);

            var topIndices = scope.IsProbe
                ? Tensor<int>.CreateDeferred((int[])outShape.Clone())
                : new Tensor<int>((int[])outShape.Clone());
            var capturedInput = logits;
            var capturedOutShape = (int[])outShape.Clone();

            var topProbs = scope.RecordVariadic(
                LazyNodeType.Custom,
                "TemperatureSoftmaxTopK",
                new[] { capturedInput },
                outShape,
                (eng, output) =>
                {
                    int liveCols = capturedInput._shape[capturedInput.Rank - 1];
                    int liveRows = capturedInput.Length / liveCols;
                    var liveShape = (int[])capturedOutShape.Clone();
                    liveShape[liveShape.Length - 1] = k;
                    var probsOut = new float[checked(liveRows * k)];
                    var idxOut = new int[checked(liveRows * k)];
                    TemperatureSoftmaxTopKCoreFloat(capturedInput, liveRows, liveCols, k, (float)temperature, probsOut, idxOut);
                    WriteArrayInto(eng, idxOut, liveShape, topIndices);
                    WriteArrayInto(eng, probsOut, liveShape, output);
                },
                null,
                new object[] { temperature, k });

            scope.RegisterAuxiliaryOutput(topIndices, topProbs);
            if (topProbs.LazySource is LazyNode<float> probsNode)
            {
                probsNode.AuxiliaryOutput = topIndices;
                topIndices.LazySource = probsNode;
            }
            return (topProbs, topIndices);
        }

        var probsData = new float[checked(rows * k)];
        var indicesData = new int[checked(rows * k)];
        TemperatureSoftmaxTopKCoreFloat(logits, rows, cols, k, (float)temperature, probsData, indicesData);
        return (new Tensor<float>(probsData, outShape), new Tensor<int>(indicesData, (int[])outShape.Clone()));
    }

    private static void TemperatureSoftmaxTopKCoreFloat(
        Tensor<float> logits,
        int rows,
        int cols,
        int k,
        float temperature,
        float[] topProbs,
        int[] topIndices)
    {
        var z = ReadableBacking(logits, out int zOff);
        float invTemp = 1f / temperature;

        CpuParallelSettings.ParallelForOrSerial(0, rows, 4L * rows * (cols + k), r =>
        {
            int zo = zOff + r * cols;
            float maxZ = SimdRowMax(z, zo, cols);
            float logSumExp;
            if (float.IsNaN(maxZ) || float.IsPositiveInfinity(maxZ) || float.IsNegativeInfinity(maxZ))
            {
                logSumExp = float.NaN;
            }
            else
            {
                Span<float> raw = stackalloc float[SimdExpTileSize];
                Span<float> tile = stackalloc float[SimdExpTileSize];
                float sumExp = 0f;
                for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
                {
                    int len = Math.Min(SimdExpTileSize, cols - c0);
                    var rSpan = raw.Slice(0, len);
                    var sSpan = tile.Slice(0, len);
                    for (int i = 0; i < len; i++)
                        rSpan[i] = (z[zo + c0 + i] - maxZ) * invTemp;
                    Simd.SimdKernels.Exp(rSpan, sSpan);
                    for (int i = 0; i < len; i++)
                    {
                        if (rSpan[i] <= ExactFp32ExpZeroCutoff) sSpan[i] = 0f;
                    }
                    sumExp += SimdSpanSum(sSpan);
                }
                logSumExp = (float)Math.Log(sumExp);
            }

            int outBase = r * k;
            if (k <= 64)
            {
                SelectTopKInsertionFloat(z, zo, cols, k, maxZ, invTemp, logSumExp, topProbs, topIndices, outBase);
            }
            else
            {
                SelectTopKHeapFloat(z, zo, cols, k, maxZ, invTemp, logSumExp, topProbs, topIndices, outBase);
            }
        }, deterministicSafe: true);
    }

    private static void SelectTopKInsertionFloat(
        float[] z,
        int zo,
        int cols,
        int k,
        float maxZ,
        float invTemp,
        float logSumExp,
        float[] topProbs,
        int[] topIndices,
        int outBase)
    {
        Span<float> tv = stackalloc float[k];
        Span<int> ti = stackalloc int[k];
        int count = 0;
        for (int c = 0; c < cols; c++)
        {
            float v = z[zo + c];
            if (count == k && !TopKBeforeFloat(v, c, tv[k - 1], ti[k - 1]))
                continue;

            int pos = count;
            for (int j = 0; j < count; j++)
            {
                if (TopKBeforeFloat(v, c, tv[j], ti[j]))
                {
                    pos = j;
                    break;
                }
            }
            if (pos < k)
            {
                int last = count < k ? count : k - 1;
                for (int m = last; m > pos; m--)
                {
                    tv[m] = tv[m - 1];
                    ti[m] = ti[m - 1];
                }
                tv[pos] = v;
                ti[pos] = c;
                if (count < k) count++;
            }
        }
        for (int j = 0; j < k; j++)
        {
            float wv = tv[j];
            topProbs[outBase + j] = float.IsNaN(wv) || float.IsNaN(logSumExp)
                ? float.NaN
                : (float)Math.Exp((wv - maxZ) * invTemp - logSumExp);
            topIndices[outBase + j] = ti[j];
        }
    }

    private static void SelectTopKHeapFloat(
        float[] z,
        int zo,
        int cols,
        int k,
        float maxZ,
        float invTemp,
        float logSumExp,
        float[] topProbs,
        int[] topIndices,
        int outBase)
    {
        float[] heapV = ArrayPool<float>.Shared.Rent(k);
        int[] heapI = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                heapV[c] = z[zo + c];
                heapI[c] = c;
            }
            for (int idx = (k >> 1) - 1; idx >= 0; idx--)
                SiftDownWorstFirstFloat(heapV, heapI, idx, k);

            for (int c = k; c < cols; c++)
            {
                float v = z[zo + c];
                if (TopKBeforeFloat(v, c, heapV[0], heapI[0]))
                {
                    heapV[0] = v;
                    heapI[0] = c;
                    SiftDownWorstFirstFloat(heapV, heapI, 0, k);
                }
            }

            for (int end = k - 1; end >= 0; end--)
            {
                float wv = heapV[0];
                int wi = heapI[0];
                topProbs[outBase + end] = float.IsNaN(wv) || float.IsNaN(logSumExp)
                    ? float.NaN
                    : (float)Math.Exp((wv - maxZ) * invTemp - logSumExp);
                topIndices[outBase + end] = wi;
                heapV[0] = heapV[end];
                heapI[0] = heapI[end];
                if (end > 0)
                    SiftDownWorstFirstFloat(heapV, heapI, 0, end);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(heapV);
            ArrayPool<int>.Shared.Return(heapI);
        }
    }

    private static bool TopKBeforeFloat(float va, int ia, float vb, int ib)
    {
        bool na = float.IsNaN(va);
        bool nb = float.IsNaN(vb);
        if (na != nb) return na;
        if (!na)
        {
            if (va > vb) return true;
            if (va < vb) return false;
        }
        return ia < ib;
    }

    private static void SiftDownWorstFirstFloat(float[] hv, int[] hi, int root, int count)
    {
        while (true)
        {
            int left = (root << 1) + 1;
            if (left >= count) break;
            int worst = root;
            if (TopKBeforeFloat(hv[worst], hi[worst], hv[left], hi[left]))
                worst = left;
            int right = left + 1;
            if (right < count && TopKBeforeFloat(hv[worst], hi[worst], hv[right], hi[right]))
                worst = right;
            if (worst == root) break;
            (hv[root], hv[worst]) = (hv[worst], hv[root]);
            (hi[root], hi[worst]) = (hi[worst], hi[root]);
            root = worst;
        }
    }

    // =====================================================================
    // Exact CPU float64 implementations (1e-15 IEEE-754 double precision)
    // =====================================================================

    internal sealed class FullDistillationDoubleState : Compilation.ISignatureConfiguredState
    {
        public const int Stride = 6; // [maxS, logSumST, maxT, logSumTT, logSumS1, rowTotal]

        public FullDistillationDoubleState(int rows, int cols, double temperature, double alpha, bool hasDenseTargets, Tensor<int>? targetIndices)
        {
            Rows = rows;
            Cols = cols;
            Temperature = temperature;
            Alpha = alpha;
            HasDenseTargets = hasDenseTargets;
            TargetIndices = targetIndices;
            RowStats = new double[checked(rows * Stride)];
        }

        public int Rows { get; private set; }
        public int Cols { get; private set; }
        public double Temperature { get; }
        public double Alpha { get; }
        public bool HasDenseTargets { get; }
        public Tensor<int>? TargetIndices { get; }

        // Rows, Cols and RowStats are rewritten from the live operands on every replay; only these are frozen.
        object?[] Compilation.ISignatureConfiguredState.SignatureConfiguration
            => new object?[] { Temperature, Alpha, HasDenseTargets, TargetIndices };
        public double[] RowStats { get; private set; }

        public void EnsureShape(int rows, int cols)
        {
            Rows = rows;
            Cols = cols;
            int needed = checked(rows * Stride);
            if (RowStats.Length < needed)
                RowStats = new double[needed];
        }
    }

    private Tensor<double> ExecuteFullDistillationCpuDouble(
        Tensor<double> studentLogits,
        Tensor<double> teacherLogits,
        Tensor<double>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols,
        double temperature,
        double alpha,
        Tensor<double>? componentAccumulator)
    {
        var state = new FullDistillationDoubleState(rows, cols, temperature, alpha, trueTargets is not null, trueTargetIndices);

        if (GraphMode.IsActive)
        {
            if (GraphMode.Current is not { } scope || !scope.BindEngine(this))
                return DistillationKlCrossEntropyDecomposed(this, studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha, componentAccumulator);

            var refreshTargetIdx = trueTargetIndices is null ? null : CaptureIndexProducers(trueTargetIndices, "DistillationKlCrossEntropy");
            var operands = trueTargets is not null
                ? new List<Tensor<double>> { studentLogits, teacherLogits, trueTargets }
                : new List<Tensor<double>> { studentLogits, teacherLogits };
            int diffCount = operands.Count;
            DependOnIndexTensor(scope, trueTargetIndices, operands);
            var capturedOperands = operands.ToArray();

            return RecordDistillationLoss(scope, "DistillationKlCrossEntropy", capturedOperands, componentAccumulator, diffCount,
                (eng, output) =>
                {
                    refreshTargetIdx?.Invoke(eng);
                    var s = capturedOperands[0];
                    var t = capturedOperands[1];
                    var d = state.HasDenseTargets ? capturedOperands[2] : null;
                    int liveCols = s._shape[s.Rank - 1];
                    int liveRows = s.Length / liveCols;
                    state.EnsureShape(liveRows, liveCols);
                    if (state.TargetIndices is { } liveIdx)
                        ValidateHostTargetIndices(liveIdx, liveRows, liveCols);
                    var liveComps = CreateDistillationComponentRows(componentAccumulator, liveRows);
                    double loss = FullDistillationForwardDouble(s, t, d, state.TargetIndices, state, liveComps?.Values);
                    if (liveComps is { } liveBatch)
                        AddDistillationComponentRows(eng, liveBatch.Values, liveRows, liveBatch.Accumulator);
                    WriteScalarDoubleInto(eng, loss, output);
                },
                FullDistillationBackwardDouble,
                new object[] { state });
        }

        if (DifferentiableOps.IsRecording<double>() && trueTargetIndices is not null)
        {
            state = new FullDistillationDoubleState(
                rows, cols, temperature, alpha, trueTargets is not null,
                new Tensor<int>(trueTargetIndices.ToArray(), (int[])trueTargetIndices._shape.Clone()));
        }

        var comps = CreateDistillationComponentRows(componentAccumulator, rows);
        double lossVal = FullDistillationForwardDouble(studentLogits, teacherLogits, trueTargets, state.TargetIndices, state, comps?.Values);
        if (comps is { } batch)
            AddDistillationComponentRows(this, batch.Values, rows, batch.Accumulator);
        var result = new Tensor<double>(new[] { lossVal }, Array.Empty<int>());
        var tapeInputs = trueTargets is not null
            ? new[] { studentLogits, teacherLogits, trueTargets }
            : new[] { studentLogits, teacherLogits };
        DifferentiableOps.RecordIfActive("DistillationKlCrossEntropy", result, tapeInputs, FullDistillationBackwardDouble, new object[] { state });
        return result;
    }

    private static double FullDistillationForwardDouble(
        Tensor<double> studentLogits,
        Tensor<double> teacherLogits,
        Tensor<double>? trueTargets,
        Tensor<int>? targetIndices,
        FullDistillationDoubleState state,
        double[]? comps = null)
    {
        var zs = ReadableBacking(studentLogits, out int zsOff);
        var zt = ReadableBacking(teacherLogits, out int ztOff);
        double[]? dense = null;
        int denseOff = 0;
        if (trueTargets is not null)
            dense = ReadableBacking(trueTargets, out denseOff);

        int[]? idxArr = null;
        int idxOff = 0;
        if (targetIndices is not null)
            idxArr = ReadableBacking(targetIndices, out idxOff);

        int rows = state.Rows;
        int cols = state.Cols;
        double temp = state.Temperature;
        double invTemp = 1.0 / temp;
        double tempSq = temp * temp;
        bool hasLabels = (dense is not null || idxArr is not null) && state.Alpha > 0.0;
        double alpha = hasLabels ? state.Alpha : 0.0;
        double softWeight = hasLabels ? (1.0 - state.Alpha) : 1.0;
        var stats = state.RowStats;

        CpuParallelSettings.ParallelForOrSerial(0, rows, 8L * rows * cols, r =>
        {
            int so = zsOff + r * cols;
            int to = ztOff + r * cols;
            int stBase = r * FullDistillationDoubleState.Stride;
            bool rowLabeled = comps is not null && hasLabels && (idxArr is null || (uint)idxArr[idxOff + r] < (uint)cols);
            double maxS = double.NegativeInfinity;
            double maxT = double.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                double sv = zs[so + c];
                double tv = zt[to + c];
                if (double.IsNaN(sv)) maxS = double.NaN;
                else if (sv > maxS) maxS = sv;
                if (double.IsNaN(tv)) maxT = double.NaN;
                else if (tv > maxT) maxT = tv;
            }

            if (double.IsNaN(maxS) || double.IsNaN(maxT) || double.IsPositiveInfinity(maxS) || double.IsNegativeInfinity(maxS)
                || double.IsPositiveInfinity(maxT) || double.IsNegativeInfinity(maxT))
            {
                for (int sIdx = 0; sIdx < FullDistillationDoubleState.Stride; sIdx++)
                    stats[stBase + sIdx] = double.NaN;
                if (comps is not null)
                {
                    int cb = r * DistillationLossComponents.Count;
                    comps[cb + DistillationLossComponents.SoftKlTemperatureScaled] = double.NaN;
                    comps[cb + DistillationLossComponents.HardCrossEntropy] = rowLabeled ? double.NaN : 0;
                    comps[cb + DistillationLossComponents.TeacherEntropy] = double.NaN;
                    comps[cb + DistillationLossComponents.Top1Agreement] = double.NaN;
                    comps[cb + DistillationLossComponents.Rows] = 1.0;
                    comps[cb + DistillationLossComponents.LabeledRows] = rowLabeled ? 1.0 : 0.0;
                }
                return;
            }

            double sumST = 0.0;
            double sumTT = 0.0;
            double sumS1 = 0.0;
            for (int c = 0; c < cols; c++)
            {
                sumST += Math.Exp((zs[so + c] - maxS) * invTemp);
                sumTT += Math.Exp((zt[to + c] - maxT) * invTemp);
                if (hasLabels)
                    sumS1 += Math.Exp(zs[so + c] - maxS);
            }

            double logSumST = Math.Log(sumST);
            double logSumTT = Math.Log(sumTT);
            double logSumS1 = hasLabels ? Math.Log(sumS1) : 0.0;

            double entRow = 0.0;
            double agreeRow = 0.0;
            double klRow = 0.0;
            double hardRow = 0.0;
            int doff = denseOff + r * cols;
            for (int c = 0; c < cols; c++)
            {
                double u = (zt[to + c] - maxT) * invTemp - logSumTT;
                double pT = Math.Exp(u);
                if (comps is not null)
                {
                    if (pT > 0.0) entRow -= pT * u;
                    if (zs[so + c] >= maxS && zt[to + c] >= maxT) agreeRow = 1.0;
                }
                if (pT > 0.0)
                {
                    double v = (zs[so + c] - maxS) * invTemp - logSumST;
                    klRow += pT * (u - v);
                }
                if (hasLabels && dense is not null)
                {
                    double yv = dense[doff + c];
                    if (double.IsNaN(yv) || Math.Abs(yv) > 0.0)
                        hardRow -= yv * ((zs[so + c] - maxS) - logSumS1);
                }
            }

            if (hasLabels && idxArr is not null)
            {
                int y = idxArr[idxOff + r];
                if (y >= 0 && y < cols)
                    hardRow = -((zs[so + y] - maxS) - logSumS1);
            }

            if (comps is not null)
            {
                int cb = r * DistillationLossComponents.Count;
                comps[cb + DistillationLossComponents.SoftKlTemperatureScaled] = klRow * tempSq;
                comps[cb + DistillationLossComponents.HardCrossEntropy] = hasLabels ? hardRow : 0.0;
                comps[cb + DistillationLossComponents.TeacherEntropy] = entRow;
                comps[cb + DistillationLossComponents.Top1Agreement] = agreeRow;
                comps[cb + DistillationLossComponents.Rows] = 1.0;
                comps[cb + DistillationLossComponents.LabeledRows] = rowLabeled ? 1.0 : 0.0;
            }
            stats[stBase] = maxS;
            stats[stBase + 1] = logSumST;
            stats[stBase + 2] = maxT;
            stats[stBase + 3] = logSumTT;
            stats[stBase + 4] = logSumS1;
            stats[stBase + 5] = softWeight * (klRow * tempSq) + alpha * hardRow;
        }, deterministicSafe: true);

        double total = 0.0;
        for (int r = 0; r < rows; r++)
            total += stats[r * FullDistillationDoubleState.Stride + 5];
        return total / rows;
    }

    private static void FullDistillationBackwardDouble(
        Tensor<double> gradOutput,
        Tensor<double>[] inputs,
        Tensor<double> output,
        object[] savedState,
        IEngine engine,
        Dictionary<Tensor<double>, Tensor<double>> grads)
    {
        var state = (FullDistillationDoubleState)savedState[0];
        if (BackwardFunctions<double>.CreatesGraph
            && FullDistillationBackwardDoubleCreateGraph(gradOutput, inputs, engine, grads, state))
        {
            return;
        }

        ExecuteFullDistillationBackwardDouble(gradOutput, inputs, engine, grads, state);
    }

    private static bool FullDistillationBackwardDoubleCreateGraph(
        Tensor<double> gradOutput,
        Tensor<double>[] inputs,
        IEngine engine,
        Dictionary<Tensor<double>, Tensor<double>> grads,
        FullDistillationDoubleState state)
    {
        var student = inputs[0];
        var teacher = inputs[1];
        var denseTargets = state.HasDenseTargets && inputs.Length > 2 ? inputs[2] : null;
        var diffInputs = denseTargets is not null
            ? new[] { student, teacher, denseTargets }
            : new[] { student, teacher };
        return BackwardFunctions<double>.TryCompositeBackward(
            gradOutput,
            diffInputs,
            engine,
            grads,
            e => DistillationKlCrossEntropyDecomposed(e, student, teacher, denseTargets, state.TargetIndices, state.Temperature, state.Alpha));
    }

    private static void ExecuteFullDistillationBackwardDouble(
        Tensor<double> gradOutput,
        Tensor<double>[] inputs,
        IEngine engine,
        Dictionary<Tensor<double>, Tensor<double>> grads,
        FullDistillationDoubleState state)
    {
        var student = inputs[0];
        var teacher = inputs[1];
        var denseTargets = state.HasDenseTargets && inputs.Length > 2 ? inputs[2] : null;

        bool needStudent = DifferentiableOps.IsGradientRequired(student);
        bool needTeacher = DifferentiableOps.IsGradientRequired(teacher);
        bool needTargets = denseTargets is not null && state.Alpha > 0.0 && DifferentiableOps.IsGradientRequired(denseTargets);
        if (!needStudent && !needTeacher && !needTargets)
            return;

        var g = ReadableBacking(gradOutput, out int gOff);
        int rows = state.Rows;
        int cols = state.Cols;
        int totalElements = checked(rows * cols);
        double upstream = g[gOff] / rows;
        double temp = state.Temperature;
        double invTemp = 1.0 / temp;
        bool hasLabels = (denseTargets is not null || state.TargetIndices is not null) && state.Alpha > 0.0;
        double alpha = hasLabels ? state.Alpha : 0.0;
        double softWeight = hasLabels ? (1.0 - state.Alpha) : 1.0;

        var zs = ReadableBacking(student, out int zsOff);
        var zt = ReadableBacking(teacher, out int ztOff);
        double[]? dense = null;
        int denseOff = 0;
        if (denseTargets is not null)
            dense = ReadableBacking(denseTargets, out denseOff);

        int[]? idxArr = null;
        int idxOff = 0;
        if (state.TargetIndices is { } tIdx)
            idxArr = ReadableBacking(tIdx, out idxOff);

        double[]? dsArr = needStudent ? new double[totalElements] : null;
        double[]? dtArr = needTeacher ? new double[totalElements] : null;
        double[]? dyArr = needTargets ? new double[totalElements] : null;
        var stats = state.RowStats;

        long workUnits = 6L * rows * cols;
        if (rows > 1 && workUnits >= ParallelRowWorkThreshold)
        {
            FullDistillationBackwardDoubleParallel(
                rows, cols, zs, zsOff, zt, ztOff, dense, denseOff, idxArr, idxOff,
                stats, upstream, temp, invTemp, hasLabels, alpha, softWeight, dsArr, dtArr, dyArr);
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                FullDistillationBackwardDoubleRow(
                    r, cols, zs, zsOff, zt, ztOff, dense, denseOff, idxArr, idxOff,
                    stats, upstream, temp, invTemp, hasLabels, alpha, softWeight, dsArr, dtArr, dyArr);
            }
        }

        if (dsArr is not null)
            DifferentiableOps.AccumulateGrad(grads, student, new Tensor<double>(dsArr, (int[])student._shape.Clone()), engine);
        if (dtArr is not null)
            DifferentiableOps.AccumulateGrad(grads, teacher, new Tensor<double>(dtArr, (int[])teacher._shape.Clone()), engine);
        if (denseTargets is not null && dyArr is not null)
            DifferentiableOps.AccumulateGrad(grads, denseTargets, new Tensor<double>(dyArr, (int[])denseTargets._shape.Clone()), engine);
    }

    private static void FullDistillationBackwardDoubleParallel(
        int rows,
        int cols,
        double[] zs,
        int zsOff,
        double[] zt,
        int ztOff,
        double[]? dense,
        int denseOff,
        int[]? idxArr,
        int idxOff,
        double[] stats,
        double upstream,
        double temp,
        double invTemp,
        bool hasLabels,
        double alpha,
        double softWeight,
        double[]? dsArr,
        double[]? dtArr,
        double[]? dyArr)
    {
        CpuParallelSettings.ParallelForOrSerial(0, rows, 6L * rows * cols, r =>
            FullDistillationBackwardDoubleRow(
                r, cols, zs, zsOff, zt, ztOff, dense, denseOff, idxArr, idxOff,
                stats, upstream, temp, invTemp, hasLabels, alpha, softWeight, dsArr, dtArr, dyArr),
            deterministicSafe: true);
    }

    private static void FullDistillationBackwardDoubleRow(
        int r,
        int cols,
        double[] zs,
        int zsOff,
        double[] zt,
        int ztOff,
        double[]? dense,
        int denseOff,
        int[]? idxArr,
        int idxOff,
        double[] stats,
        double upstream,
        double temp,
        double invTemp,
        bool hasLabels,
        double alpha,
        double softWeight,
        double[]? dsArr,
        double[]? dtArr,
        double[]? dyArr)
    {
        int outOff = r * cols;
        int so = zsOff + outOff;
        int to = ztOff + outOff;
        int doff = denseOff + outOff;
        int stBase = r * FullDistillationDoubleState.Stride;
        double maxS = stats[stBase];
        double logSumST = stats[stBase + 1];
        double maxT = stats[stBase + 2];
        double logSumTT = stats[stBase + 3];
        double logSumS1 = stats[stBase + 4];

        if (double.IsNaN(maxS) || double.IsNaN(maxT) || double.IsNaN(upstream))
        {
            if (dsArr is not null)
            {
                for (int c = 0; c < cols; c++) dsArr[outOff + c] = double.NaN;
            }
            if (dtArr is not null)
            {
                for (int c = 0; c < cols; c++) dtArr[outOff + c] = double.NaN;
            }
            if (dyArr is not null)
            {
                for (int c = 0; c < cols; c++) dyArr[outOff + c] = double.NaN;
            }
            return;
        }

        double rowTargetSum = 0.0;
        if (hasLabels && dense is not null && dsArr is not null)
        {
            for (int c = 0; c < cols; c++)
                rowTargetSum += dense[doff + c];
        }

        double rowKl = 0.0;
        if (dtArr is not null)
        {
            for (int c = 0; c < cols; c++)
            {
                double u = (zt[to + c] - maxT) * invTemp - logSumTT;
                double pT = Math.Exp(u);
                if (pT > 0.0)
                {
                    double v = (zs[so + c] - maxS) * invTemp - logSumST;
                    rowKl += pT * (u - v);
                }
            }
        }

        int validIdx = -1;
        if (hasLabels && idxArr is not null)
        {
            int y = idxArr[idxOff + r];
            if (y >= 0 && y < cols) validIdx = y;
        }

        double softScale = upstream * softWeight * temp;
        double hardScale = upstream * alpha;

        for (int c = 0; c < cols; c++)
        {
            double u = (zt[to + c] - maxT) * invTemp - logSumTT;
            double v = (zs[so + c] - maxS) * invTemp - logSumST;
            double pTT = Math.Exp(u);

            if (dsArr is not null)
            {
                double pST = Math.Exp(v);
                double gradVal = softScale * (pST - pTT);
                if (hasLabels)
                {
                    double pS1 = Math.Exp((zs[so + c] - maxS) - logSumS1);
                    if (dense is not null)
                        gradVal += hardScale * (rowTargetSum * pS1 - dense[doff + c]);
                    else if (validIdx >= 0)
                        gradVal += hardScale * (pS1 - ((c == validIdx) ? 1.0 : 0.0));
                }
                dsArr[outOff + c] = gradVal;
            }

            if (dtArr is not null)
                dtArr[outOff + c] = pTT > 0.0 ? softScale * pTT * ((u - v) - rowKl) : 0.0;

            if (dyArr is not null)
                dyArr[outOff + c] = -hardScale * ((zs[so + c] - maxS) - logSumS1);
        }
    }

    internal sealed class SparseDistillationDoubleState : Compilation.ISignatureConfiguredState
    {
        public const int Stride = 7; // [maxS, logSumST, logSumS1, mTeacher, qTail, logSTail, rowTotal]

        public SparseDistillationDoubleState(
            int rows,
            int cols,
            int k,
            double temperature,
            double alpha,
            bool hasDenseTargets,
            Tensor<int> topIndices,
            Tensor<int>? targetIndices)
        {
            Rows = rows;
            Cols = cols;
            K = k;
            Temperature = temperature;
            Alpha = alpha;
            HasDenseTargets = hasDenseTargets;
            TopIndices = topIndices;
            TargetIndices = targetIndices;
            RowStats = new double[checked(rows * Stride)];
        }

        public int Rows { get; private set; }
        public int Cols { get; private set; }
        public int K { get; private set; }
        public double Temperature { get; }
        public double Alpha { get; }
        public bool HasDenseTargets { get; }
        public Tensor<int> TopIndices { get; }
        public Tensor<int>? TargetIndices { get; }

        // Rows, Cols and RowStats are rewritten from the live operands on every replay; only these are frozen.
        object?[] Compilation.ISignatureConfiguredState.SignatureConfiguration
            => new object?[] { Temperature, Alpha, HasDenseTargets, K, TopIndices, TargetIndices };
        public double[] RowStats { get; private set; }

        public void EnsureShape(int rows, int cols, int k)
        {
            Rows = rows;
            Cols = cols;
            K = k;
            int needed = checked(rows * Stride);
            if (RowStats.Length < needed)
                RowStats = new double[needed];
        }
    }

    private Tensor<double> ExecuteSparseDistillationCpuDouble(
        Tensor<double> studentLogits,
        Tensor<double> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<double>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols,
        int k,
        double temperature,
        double alpha,
        Tensor<double>? componentAccumulator)
    {
        var state = new SparseDistillationDoubleState(rows, cols, k, temperature, alpha, trueTargets is not null, teacherTopIndices, trueTargetIndices);

        if (GraphMode.IsActive)
        {
            if (GraphMode.Current is not { } scope || !scope.BindEngine(this))
            {
                return SparseTopKTailDistillationLossDecomposed(
                    this, studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha, componentAccumulator);
            }

            var refreshTopIdx = CaptureIndexProducers(teacherTopIndices, "SparseTopKTailDistillationLoss");
            var refreshTgtIdx = trueTargetIndices is null ? null : CaptureIndexProducers(trueTargetIndices, "SparseTopKTailDistillationLoss");
            var operands = trueTargets is not null
                ? new List<Tensor<double>> { studentLogits, teacherTopProbs, trueTargets }
                : new List<Tensor<double>> { studentLogits, teacherTopProbs };
            int diffCount = operands.Count;
            DependOnIndexTensor(scope, teacherTopIndices, operands);
            DependOnIndexTensor(scope, trueTargetIndices, operands);
            var capturedOperands = operands.ToArray();

            return RecordDistillationLoss(scope, "SparseTopKTailDistillationLoss", capturedOperands, componentAccumulator, diffCount,
                (eng, output) =>
                {
                    refreshTopIdx?.Invoke(eng);
                    refreshTgtIdx?.Invoke(eng);
                    var s = capturedOperands[0];
                    var q = capturedOperands[1];
                    var d = state.HasDenseTargets ? capturedOperands[2] : null;
                    int liveCols = s._shape[s.Rank - 1];
                    int liveRows = s.Length / liveCols;
                    int liveK = q._shape[q.Rank - 1];
                    state.EnsureShape(liveRows, liveCols, liveK);
                    ValidateHostSparseTopIndices(state.TopIndices, liveRows, liveCols, liveK);
                    if (state.TargetIndices is { } liveIdx)
                        ValidateHostTargetIndices(liveIdx, liveRows, liveCols);
                    var liveComps = CreateDistillationComponentRows(componentAccumulator, liveRows);
                    double loss = SparseDistillationForwardDouble(s, q, state.TopIndices, d, state.TargetIndices, state, liveComps?.Values);
                    if (liveComps is { } liveBatch)
                        AddDistillationComponentRows(eng, liveBatch.Values, liveRows, liveBatch.Accumulator);
                    WriteScalarDoubleInto(eng, loss, output);
                },
                SparseDistillationBackwardDouble,
                new object[] { state });
        }

        if (DifferentiableOps.IsRecording<double>())
        {
            var snapTop = new Tensor<int>(teacherTopIndices.ToArray(), (int[])teacherTopIndices._shape.Clone());
            var snapTgt = trueTargetIndices is null ? null : new Tensor<int>(trueTargetIndices.ToArray(), (int[])trueTargetIndices._shape.Clone());
            state = new SparseDistillationDoubleState(rows, cols, k, temperature, alpha, trueTargets is not null, snapTop, snapTgt);
        }

        var comps = CreateDistillationComponentRows(componentAccumulator, rows);
        double lossVal = SparseDistillationForwardDouble(studentLogits, teacherTopProbs, state.TopIndices, trueTargets, state.TargetIndices, state, comps?.Values);
        if (comps is { } batch)
            AddDistillationComponentRows(this, batch.Values, rows, batch.Accumulator);
        var result = new Tensor<double>(new[] { lossVal }, Array.Empty<int>());
        var tapeInputs = trueTargets is not null
            ? new[] { studentLogits, teacherTopProbs, trueTargets }
            : new[] { studentLogits, teacherTopProbs };
        DifferentiableOps.RecordIfActive("SparseTopKTailDistillationLoss", result, tapeInputs, SparseDistillationBackwardDouble, new object[] { state });
        return result;
    }

    private static double SparseDistillationForwardDouble(
        Tensor<double> studentLogits,
        Tensor<double> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<double>? trueTargets,
        Tensor<int>? targetIndices,
        SparseDistillationDoubleState state,
        double[]? comps = null)
    {
        var zs = ReadableBacking(studentLogits, out int zsOff);
        var qTop = ReadableBacking(teacherTopProbs, out int qOff);
        var topIdx = ReadableBacking(teacherTopIndices, out int topOff);
        double[]? dense = null;
        int denseOff = 0;
        if (trueTargets is not null)
            dense = ReadableBacking(trueTargets, out denseOff);

        int[]? tgtIdx = null;
        int tgtOff = 0;
        if (targetIndices is not null)
            tgtIdx = ReadableBacking(targetIndices, out tgtOff);

        int rows = state.Rows;
        int cols = state.Cols;
        int k = state.K;
        double temp = state.Temperature;
        double invTemp = 1.0 / temp;
        double tempSq = temp * temp;
        bool hasLabels = (dense is not null || tgtIdx is not null) && state.Alpha > 0.0;
        double alpha = hasLabels ? state.Alpha : 0.0;
        double softWeight = hasLabels ? (1.0 - state.Alpha) : 1.0;
        var stats = state.RowStats;

        CpuParallelSettings.ParallelForOrSerial(0, rows, 4L * rows * (cols + k), r =>
        {
            int so = zsOff + r * cols;
            int qo = qOff + r * k;
            int io = topOff + r * k;
            int stBase = r * SparseDistillationDoubleState.Stride;
            bool rowLabeled = comps is not null && hasLabels && (tgtIdx is null || (uint)tgtIdx[tgtOff + r] < (uint)cols);

            double maxS = double.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                double sv = zs[so + c];
                if (double.IsNaN(sv)) maxS = double.NaN;
                else if (sv > maxS) maxS = sv;
            }

            if (double.IsNaN(maxS) || double.IsPositiveInfinity(maxS) || double.IsNegativeInfinity(maxS))
            {
                for (int sIdx = 0; sIdx < SparseDistillationDoubleState.Stride; sIdx++)
                    stats[stBase + sIdx] = double.NaN;
                if (comps is not null)
                {
                    int cb = r * DistillationLossComponents.Count;
                    comps[cb + DistillationLossComponents.SoftKlTemperatureScaled] = double.NaN;
                    comps[cb + DistillationLossComponents.HardCrossEntropy] = rowLabeled ? double.NaN : 0;
                    comps[cb + DistillationLossComponents.TeacherEntropy] = double.NaN;
                    comps[cb + DistillationLossComponents.Top1Agreement] = double.NaN;
                    comps[cb + DistillationLossComponents.Rows] = 1.0;
                    comps[cb + DistillationLossComponents.LabeledRows] = rowLabeled ? 1.0 : 0.0;
                }
                return;
            }

            double sumST = 0.0;
            double sumS1 = 0.0;
            for (int c = 0; c < cols; c++)
            {
                sumST += Math.Exp((zs[so + c] - maxS) * invTemp);
                if (hasLabels)
                    sumS1 += Math.Exp(zs[so + c] - maxS);
            }

            double logSumST = Math.Log(sumST);
            double logSumS1 = hasLabels ? Math.Log(sumS1) : 0.0;

            double entRow = 0.0;
            double mTeacher = 0.0;
            double sTop = 0.0;
            double sumTopKl = 0.0;
            for (int j = 0; j < k; j++)
            {
                int idx = topIdx[io + j];
                double q = qTop[qo + j];
                double stuLog = (zs[so + idx] - maxS) * invTemp - logSumST;
                mTeacher += q;
                sTop += Math.Exp(stuLog);
                if (double.IsNaN(q))
                    sumTopKl = double.NaN;
                else if (q > 0.0)
                    sumTopKl += q * (Math.Log(q) - stuLog);
                if (comps is not null && (q > 0.0 || double.IsNaN(q))) entRow -= q * Math.Log(q);
            }

            double qTail = 0.0;
            double logSTail = double.NegativeInfinity;
            double rowKl = sumTopKl;

            if (k < cols)
            {
                qTail = double.IsNaN(mTeacher) ? double.NaN : Math.Max(0.0, 1.0 - mTeacher);
                double fastTail = 1.0 - sTop;
                logSTail = fastTail > SparseTailFastThresholdDouble
                    ? Math.Log(fastTail)
                    : ComputeExactTailLseDouble(zs, so, cols, topIdx, io, k, maxS, invTemp, logSumST);

                if (double.IsNaN(qTail))
                    rowKl = double.NaN;
                else if (qTail > 0.0)
                    rowKl += qTail * (Math.Log(qTail) - logSTail);
                if (comps is not null && qTail > 0.0) entRow -= qTail * Math.Log(qTail);
            }

            double hardRow = 0.0;
            if (hasLabels)
            {
                if (dense is not null)
                {
                    int doff = denseOff + r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        double tv = dense[doff + c];
                        if (double.IsNaN(tv) || Math.Abs(tv) > 0.0)
                            hardRow -= tv * ((zs[so + c] - maxS) - logSumS1);
                    }
                }
                else if (tgtIdx is not null)
                {
                    int y = tgtIdx[tgtOff + r];
                    if (y >= 0 && y < cols)
                        hardRow = -((zs[so + y] - maxS) - logSumS1);
                }
            }

            double agreeRow = 0.0;
            if (comps is not null)
            {
                int topJ = -1;
                double topQ = 0.0;
                for (int j = 0; j < k; j++)
                {
                    int idx = topIdx[io + j];
                    double q = qTop[qo + j];
                    if (idx >= 0 && idx < cols && (topJ < 0 || q > topQ)) { topJ = idx; topQ = q; }
                }
                if (topJ >= 0 && zs[so + topJ] >= maxS) agreeRow = 1.0;
            }
            if (comps is not null)
            {
                int cb = r * DistillationLossComponents.Count;
                comps[cb + DistillationLossComponents.SoftKlTemperatureScaled] = rowKl * tempSq;
                comps[cb + DistillationLossComponents.HardCrossEntropy] = hasLabels ? hardRow : 0.0;
                comps[cb + DistillationLossComponents.TeacherEntropy] = entRow;
                comps[cb + DistillationLossComponents.Top1Agreement] = agreeRow;
                comps[cb + DistillationLossComponents.Rows] = 1.0;
                comps[cb + DistillationLossComponents.LabeledRows] = rowLabeled ? 1.0 : 0.0;
            }
            stats[stBase] = maxS;
            stats[stBase + 1] = logSumST;
            stats[stBase + 2] = logSumS1;
            stats[stBase + 3] = mTeacher;
            stats[stBase + 4] = qTail;
            stats[stBase + 5] = logSTail;
            stats[stBase + 6] = softWeight * (rowKl * tempSq) + alpha * hardRow;
        }, deterministicSafe: true);

        double total = 0.0;
        for (int r = 0; r < rows; r++)
            total += stats[r * SparseDistillationDoubleState.Stride + 6];
        return total / rows;
    }

    private static double ComputeExactTailLseDouble(
        double[] zs, int so, int cols, int[] topIdx, int io, int k, double maxS, double invTemp, double logSumST)
    {
        byte[] rentedMask = ArrayPool<byte>.Shared.Rent(cols);
        try
        {
            Array.Clear(rentedMask, 0, cols);
            for (int j = 0; j < k; j++)
            {
                int idx = topIdx[io + j];
                if ((uint)idx < (uint)cols)
                    rentedMask[idx] = 1;
            }

            double maxTailLog = double.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                if (rentedMask[c] != 0) continue;
                double l = (zs[so + c] - maxS) * invTemp - logSumST;
                if (double.IsNaN(l)) return double.NaN;
                if (l > maxTailLog) maxTailLog = l;
            }

            if (double.IsNegativeInfinity(maxTailLog))
                return double.NegativeInfinity;

            double sumTailExp = 0.0;
            for (int c = 0; c < cols; c++)
            {
                if (rentedMask[c] != 0) continue;
                double l = (zs[so + c] - maxS) * invTemp - logSumST;
                sumTailExp += Math.Exp(l - maxTailLog);
            }
            return maxTailLog + Math.Log(sumTailExp);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rentedMask);
        }
    }

    private static void SparseDistillationBackwardDouble(
        Tensor<double> gradOutput,
        Tensor<double>[] inputs,
        Tensor<double> output,
        object[] savedState,
        IEngine engine,
        Dictionary<Tensor<double>, Tensor<double>> grads)
    {
        var state = (SparseDistillationDoubleState)savedState[0];
        if (BackwardFunctions<double>.CreatesGraph
            && SparseDistillationBackwardDoubleCreateGraph(gradOutput, inputs, engine, grads, state))
        {
            return;
        }

        ExecuteSparseDistillationBackwardDouble(gradOutput, inputs, engine, grads, state);
    }

    private static bool SparseDistillationBackwardDoubleCreateGraph(
        Tensor<double> gradOutput,
        Tensor<double>[] inputs,
        IEngine engine,
        Dictionary<Tensor<double>, Tensor<double>> grads,
        SparseDistillationDoubleState state)
    {
        var student = inputs[0];
        var topProbs = inputs[1];
        var denseTargets = state.HasDenseTargets && inputs.Length > 2 ? inputs[2] : null;
        var diffInputs = denseTargets is not null
            ? new[] { student, topProbs, denseTargets }
            : new[] { student, topProbs };
        return BackwardFunctions<double>.TryCompositeBackward(
            gradOutput,
            diffInputs,
            engine,
            grads,
            e => SparseTopKTailDistillationLossDecomposed(
                e, student, topProbs, state.TopIndices, denseTargets, state.TargetIndices, state.Temperature, state.Alpha));
    }

    private static void ExecuteSparseDistillationBackwardDouble(
        Tensor<double> gradOutput,
        Tensor<double>[] inputs,
        IEngine engine,
        Dictionary<Tensor<double>, Tensor<double>> grads,
        SparseDistillationDoubleState state)
    {
        var student = inputs[0];
        var topProbs = inputs[1];
        var denseTargets = state.HasDenseTargets && inputs.Length > 2 ? inputs[2] : null;

        bool needStudent = DifferentiableOps.IsGradientRequired(student);
        bool needTopProbs = DifferentiableOps.IsGradientRequired(topProbs);
        bool needTargets = denseTargets is not null && state.Alpha > 0.0 && DifferentiableOps.IsGradientRequired(denseTargets);
        if (!needStudent && !needTopProbs && !needTargets)
            return;

        var topIdx = ReadableBacking(state.TopIndices, out int topOff);
        var g = ReadableBacking(gradOutput, out int gOff);
        int rows = state.Rows;
        int cols = state.Cols;
        int k = state.K;
        double upstream = g[gOff] / rows;
        double temp = state.Temperature;
        double invTemp = 1.0 / temp;
        double tempSq = temp * temp;
        bool hasLabels = (denseTargets is not null || state.TargetIndices is not null) && state.Alpha > 0.0;
        double alpha = hasLabels ? state.Alpha : 0.0;
        double softWeight = hasLabels ? (1.0 - state.Alpha) : 1.0;

        var zs = ReadableBacking(student, out int zsOff);
        var qTop = ReadableBacking(topProbs, out int qOff);
        double[]? dense = null;
        int denseOff = 0;
        if (denseTargets is not null)
            dense = ReadableBacking(denseTargets, out denseOff);

        int[]? tgtIdx = null;
        int tgtOff = 0;
        if (state.TargetIndices is { } tIdx)
            tgtIdx = ReadableBacking(tIdx, out tgtOff);

        int totalLogits = checked(rows * cols);
        double[]? dsArr = needStudent ? new double[totalLogits] : null;
        double[]? dqArr = needTopProbs ? new double[checked(rows * k)] : null;
        double[]? dyArr = needTargets ? new double[totalLogits] : null;
        var stats = state.RowStats;

        long workUnits = 4L * rows * (cols + k);
        if (rows > 1 && workUnits >= ParallelRowWorkThreshold)
        {
            SparseDistillationBackwardDoubleParallel(
                rows, cols, k, zs, zsOff, qTop, qOff, topIdx, topOff, dense, denseOff, tgtIdx, tgtOff,
                stats, upstream, temp, invTemp, tempSq, hasLabels, alpha, softWeight, dsArr, dqArr, dyArr);
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                SparseDistillationBackwardDoubleRow(
                    r, cols, k, zs, zsOff, qTop, qOff, topIdx, topOff, dense, denseOff, tgtIdx, tgtOff,
                    stats, upstream, temp, invTemp, tempSq, hasLabels, alpha, softWeight, dsArr, dqArr, dyArr);
            }
        }

        if (dsArr is not null)
            DifferentiableOps.AccumulateGrad(grads, student, new Tensor<double>(dsArr, (int[])student._shape.Clone()), engine);
        if (dqArr is not null)
            DifferentiableOps.AccumulateGrad(grads, topProbs, new Tensor<double>(dqArr, (int[])topProbs._shape.Clone()), engine);
        if (denseTargets is not null && dyArr is not null)
            DifferentiableOps.AccumulateGrad(grads, denseTargets, new Tensor<double>(dyArr, (int[])denseTargets._shape.Clone()), engine);
    }

    private static void SparseDistillationBackwardDoubleParallel(
        int rows,
        int cols,
        int k,
        double[] zs,
        int zsOff,
        double[] qTop,
        int qOff,
        int[] topIdx,
        int topOff,
        double[]? dense,
        int denseOff,
        int[]? tgtIdx,
        int tgtOff,
        double[] stats,
        double upstream,
        double temp,
        double invTemp,
        double tempSq,
        bool hasLabels,
        double alpha,
        double softWeight,
        double[]? dsArr,
        double[]? dqArr,
        double[]? dyArr)
    {
        CpuParallelSettings.ParallelForOrSerial(0, rows, 4L * rows * (cols + k), r =>
            SparseDistillationBackwardDoubleRow(
                r, cols, k, zs, zsOff, qTop, qOff, topIdx, topOff, dense, denseOff, tgtIdx, tgtOff,
                stats, upstream, temp, invTemp, tempSq, hasLabels, alpha, softWeight, dsArr, dqArr, dyArr),
            deterministicSafe: true);
    }

    private static void SparseDistillationBackwardDoubleRow(
        int r,
        int cols,
        int k,
        double[] zs,
        int zsOff,
        double[] qTop,
        int qOff,
        int[] topIdx,
        int topOff,
        double[]? dense,
        int denseOff,
        int[]? tgtIdx,
        int tgtOff,
        double[] stats,
        double upstream,
        double temp,
        double invTemp,
        double tempSq,
        bool hasLabels,
        double alpha,
        double softWeight,
        double[]? dsArr,
        double[]? dqArr,
        double[]? dyArr)
    {
        int rowColOff = r * cols;
        int rowKOff = r * k;
        int so = zsOff + rowColOff;
        int qo = qOff + rowKOff;
        int io = topOff + rowKOff;
        int doff = denseOff + rowColOff;
        int stBase = r * SparseDistillationDoubleState.Stride;
        double maxS = stats[stBase];
        double logSumST = stats[stBase + 1];
        double logSumS1 = stats[stBase + 2];
        double mTeacher = stats[stBase + 3];
        double qTail = stats[stBase + 4];
        double logSTail = stats[stBase + 5];

        if (double.IsNaN(maxS) || double.IsNaN(mTeacher) || double.IsNaN(upstream))
        {
            if (dsArr is not null)
            {
                for (int c = 0; c < cols; c++) dsArr[rowColOff + c] = double.NaN;
            }
            if (dqArr is not null)
            {
                for (int j = 0; j < k; j++) dqArr[rowKOff + j] = double.NaN;
            }
            if (dyArr is not null)
            {
                for (int c = 0; c < cols; c++) dyArr[rowColOff + c] = double.NaN;
            }
            return;
        }

        double totalMass = k == cols ? mTeacher : mTeacher + qTail;
        double softScale = upstream * softWeight * temp;
        double hardScale = upstream * alpha;

        int validIdx = -1;
        if (hasLabels && tgtIdx is not null)
        {
            int y = tgtIdx[tgtOff + r];
            if (y >= 0 && y < cols) validIdx = y;
        }

        double rowTargetSum = 0.0;
        if (hasLabels && dense is not null && dsArr is not null)
        {
            for (int c = 0; c < cols; c++)
                rowTargetSum += dense[doff + c];
        }

        if (dsArr is not null)
        {
            bool activeTail = k < cols && qTail > 0.0 && !double.IsNegativeInfinity(logSTail);
            for (int c = 0; c < cols; c++)
            {
                double l = (zs[so + c] - maxS) * invTemp - logSumST;
                double pST = Math.Exp(l);
                double tailTarget = activeTail ? qTail * Math.Exp(Math.Min(l - logSTail, 2.0)) : 0.0;
                double gradVal = softScale * (totalMass * pST - tailTarget);
                if (hasLabels)
                {
                    double pS1 = Math.Exp((zs[so + c] - maxS) - logSumS1);
                    if (dense is not null)
                        gradVal += hardScale * (rowTargetSum * pS1 - dense[doff + c]);
                    else if (validIdx >= 0)
                        gradVal += hardScale * (pS1 - ((c == validIdx) ? 1.0 : 0.0));
                }
                dsArr[rowColOff + c] = gradVal;
            }

            for (int j = 0; j < k; j++)
            {
                int c = topIdx[io + j];
                double pST = Math.Exp((zs[so + c] - maxS) * invTemp - logSumST);
                double gradVal = softScale * (totalMass * pST - qTop[qo + j]);
                if (hasLabels)
                {
                    double pS1 = Math.Exp((zs[so + c] - maxS) - logSumS1);
                    if (dense is not null)
                        gradVal += hardScale * (rowTargetSum * pS1 - dense[doff + c]);
                    else if (validIdx >= 0)
                        gradVal += hardScale * (pS1 - ((c == validIdx) ? 1.0 : 0.0));
                }
                dsArr[rowColOff + c] = gradVal;
            }
        }

        if (dqArr is not null)
        {
            double qScale = upstream * softWeight * tempSq;
            bool hasActiveTailDerivative = k < cols && mTeacher < 1.0 && qTail > 0.0;
            double tailTerm = hasActiveTailDerivative ? (Math.Log(qTail) + 1.0 - logSTail) : 0.0;
            for (int j = 0; j < k; j++)
            {
                int c = topIdx[io + j];
                double q = qTop[qo + j];
                double stuLog = (zs[so + c] - maxS) * invTemp - logSumST;
                double dTop = q > 0.0 ? (Math.Log(q) + 1.0 - stuLog) : 0.0;
                dqArr[rowKOff + j] = qScale * (dTop - tailTerm);
            }
        }

        if (dyArr is not null)
        {
            for (int c = 0; c < cols; c++)
                dyArr[rowColOff + c] = -hardScale * ((zs[so + c] - maxS) - logSumS1);
        }
    }

    private (Tensor<double> TopProbs, Tensor<int> TopIndices) ExecuteTemperatureSoftmaxTopKCpuDouble(
        Tensor<double> logits,
        int rows,
        int cols,
        int k,
        double temperature,
        int[] outShape)
    {
        if (GraphMode.IsActive)
        {
            if (GraphMode.Current is not { } scope || !scope.BindEngine(this))
                return TemperatureSoftmaxTopKDecomposed(this, logits, temperature, k);

            var topIndices = scope.IsProbe
                ? Tensor<int>.CreateDeferred((int[])outShape.Clone())
                : new Tensor<int>((int[])outShape.Clone());
            var capturedInput = logits;
            var capturedOutShape = (int[])outShape.Clone();

            var topProbs = scope.RecordVariadic(
                LazyNodeType.Custom,
                "TemperatureSoftmaxTopK",
                new[] { capturedInput },
                outShape,
                (eng, output) =>
                {
                    int liveCols = capturedInput._shape[capturedInput.Rank - 1];
                    int liveRows = capturedInput.Length / liveCols;
                    var liveShape = (int[])capturedOutShape.Clone();
                    liveShape[liveShape.Length - 1] = k;
                    var probsOut = new double[checked(liveRows * k)];
                    var idxOut = new int[checked(liveRows * k)];
                    TemperatureSoftmaxTopKCoreDouble(capturedInput, liveRows, liveCols, k, temperature, probsOut, idxOut);
                    WriteArrayInto(eng, idxOut, liveShape, topIndices);
                    WriteArrayInto(eng, probsOut, liveShape, output);
                },
                null,
                new object[] { temperature, k });

            scope.RegisterAuxiliaryOutput(topIndices, topProbs);
            if (topProbs.LazySource is LazyNode<double> probsNode)
            {
                probsNode.AuxiliaryOutput = topIndices;
                topIndices.LazySource = probsNode;
            }
            return (topProbs, topIndices);
        }

        var probsData = new double[checked(rows * k)];
        var indicesData = new int[checked(rows * k)];
        TemperatureSoftmaxTopKCoreDouble(logits, rows, cols, k, temperature, probsData, indicesData);
        return (new Tensor<double>(probsData, outShape), new Tensor<int>(indicesData, (int[])outShape.Clone()));
    }

    private static void TemperatureSoftmaxTopKCoreDouble(
        Tensor<double> logits,
        int rows,
        int cols,
        int k,
        double temperature,
        double[] topProbs,
        int[] topIndices)
    {
        var z = ReadableBacking(logits, out int zOff);
        double invTemp = 1.0 / temperature;

        CpuParallelSettings.ParallelForOrSerial(0, rows, 4L * rows * (cols + k), r =>
        {
            int zo = zOff + r * cols;
            double maxZ = double.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                double v = z[zo + c];
                if (double.IsNaN(v)) maxZ = double.NaN;
                else if (v > maxZ) maxZ = v;
            }

            double logSumExp;
            if (double.IsNaN(maxZ) || double.IsPositiveInfinity(maxZ) || double.IsNegativeInfinity(maxZ))
            {
                logSumExp = double.NaN;
            }
            else
            {
                double sumExp = 0.0;
                for (int c = 0; c < cols; c++)
                    sumExp += Math.Exp((z[zo + c] - maxZ) * invTemp);
                logSumExp = Math.Log(sumExp);
            }

            SelectTopKHeapDouble(z, zo, cols, k, maxZ, invTemp, logSumExp, topProbs, topIndices, r * k);
        }, deterministicSafe: true);
    }

    private static void SelectTopKHeapDouble(
        double[] z,
        int zo,
        int cols,
        int k,
        double maxZ,
        double invTemp,
        double logSumExp,
        double[] topProbs,
        int[] topIndices,
        int outBase)
    {
        double[] heapV = ArrayPool<double>.Shared.Rent(k);
        int[] heapI = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                heapV[c] = z[zo + c];
                heapI[c] = c;
            }
            for (int idx = (k >> 1) - 1; idx >= 0; idx--)
                SiftDownWorstFirstDouble(heapV, heapI, idx, k);

            for (int c = k; c < cols; c++)
            {
                double v = z[zo + c];
                if (TopKBeforeDouble(v, c, heapV[0], heapI[0]))
                {
                    heapV[0] = v;
                    heapI[0] = c;
                    SiftDownWorstFirstDouble(heapV, heapI, 0, k);
                }
            }

            for (int end = k - 1; end >= 0; end--)
            {
                double wv = heapV[0];
                int wi = heapI[0];
                topProbs[outBase + end] = double.IsNaN(wv) || double.IsNaN(logSumExp)
                    ? double.NaN
                    : Math.Exp((wv - maxZ) * invTemp - logSumExp);
                topIndices[outBase + end] = wi;
                heapV[0] = heapV[end];
                heapI[0] = heapI[end];
                if (end > 0)
                    SiftDownWorstFirstDouble(heapV, heapI, 0, end);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(heapV);
            ArrayPool<int>.Shared.Return(heapI);
        }
    }

    private static bool TopKBeforeDouble(double va, int ia, double vb, int ib)
    {
        bool na = double.IsNaN(va);
        bool nb = double.IsNaN(vb);
        if (na != nb) return na;
        if (!na)
        {
            if (va > vb) return true;
            if (va < vb) return false;
        }
        return ia < ib;
    }

    private static void SiftDownWorstFirstDouble(double[] hv, int[] hi, int root, int count)
    {
        while (true)
        {
            int left = (root << 1) + 1;
            if (left >= count) break;
            int worst = root;
            if (TopKBeforeDouble(hv[worst], hi[worst], hv[left], hi[left]))
                worst = left;
            int right = left + 1;
            if (right < count && TopKBeforeDouble(hv[worst], hi[worst], hv[right], hi[right]))
                worst = right;
            if (worst == root) break;
            (hv[root], hv[worst]) = (hv[worst], hv[root]);
            (hi[root], hi[worst]) = (hi[worst], hi[root]);
            root = worst;
        }
    }

    // =====================================================================
    // SIMD row helpers
    // =====================================================================

    private static float SimdRowMax(float[] src, int offset, int cols)
    {
        int w = System.Numerics.Vector<float>.Count;
        int c = 0;
        float max = float.NegativeInfinity;
        if (cols >= w)
        {
            var vmax = new System.Numerics.Vector<float>(src, offset);
            if (!System.Numerics.Vector.EqualsAll(vmax, vmax)) return float.NaN;
            for (c = w; c + w <= cols; c += w)
            {
                var cur = new System.Numerics.Vector<float>(src, offset + c);
                if (!System.Numerics.Vector.EqualsAll(cur, cur)) return float.NaN;
                vmax = System.Numerics.Vector.Max(vmax, cur);
            }
            for (int lane = 0; lane < w; lane++)
            {
                float lv = vmax[lane];
                if (lv > max) max = lv;
            }
        }
        for (; c < cols; c++)
        {
            float v = src[offset + c];
            if (float.IsNaN(v)) return float.NaN;
            if (v > max) max = v;
        }
        return max;
    }

    private static float SimdSpanSum(ReadOnlySpan<float> span)
    {
        int w = System.Numerics.Vector<float>.Count;
        int i = 0;
        float sum = 0f;
#if NET8_0_OR_GREATER
        if (span.Length >= w)
        {
            var acc = System.Numerics.Vector<float>.Zero;
            for (; i + w <= span.Length; i += w)
                acc += new System.Numerics.Vector<float>(span.Slice(i, w));
            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
        }
#endif
        for (; i < span.Length; i++)
            sum += span[i];
        return sum;
    }
}
