// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    private const float SparseTailFastThresholdFloat = 1e-2f;
    private const double SparseTailFastThresholdDouble = 1e-3;
    private const int SimdExpTileSize = 256;

    /// <inheritdoc/>
    public virtual Tensor<T> TensorDistillationKlCrossEntropy<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets = null,
        Tensor<int>? trueTargetIndices = null,
        double temperature = 1.0,
        double alpha = 0.0)
    {
        ValidateFullDistillation(
            studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha,
            out int rows, out int cols);

        if (!IsDeviceEngine
            && !IsDeviceResident(studentLogits)
            && !IsDeviceResident(teacherLogits)
            && (trueTargets is null || !IsDeviceResident(trueTargets))
            && (trueTargetIndices is null || !IsDeviceResident(trueTargetIndices)))
        {
            if (trueTargetIndices is not null)
                ValidateHostTargetIndices(trueTargetIndices, rows, cols);

            if (typeof(T) == typeof(float))
            {
                return (Tensor<T>)(object)ExecuteFullDistillationCpuFloat(
                    (Tensor<float>)(object)studentLogits,
                    (Tensor<float>)(object)teacherLogits,
                    trueTargets is null ? null : (Tensor<float>)(object)trueTargets,
                    trueTargetIndices,
                    rows,
                    cols,
                    temperature,
                    alpha);
            }

            if (typeof(T) == typeof(double))
            {
                return (Tensor<T>)(object)ExecuteFullDistillationCpuDouble(
                    (Tensor<double>)(object)studentLogits,
                    (Tensor<double>)(object)teacherLogits,
                    trueTargets is null ? null : (Tensor<double>)(object)trueTargets,
                    trueTargetIndices,
                    rows,
                    cols,
                    temperature,
                    alpha);
            }
        }

        return DistillationKlCrossEntropyDecomposed(
            this, studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorSparseTopKTailDistillationLoss<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets = null,
        Tensor<int>? trueTargetIndices = null,
        double temperature = 1.0,
        double alpha = 0.0)
    {
        ValidateSparseDistillation(
            studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices,
            temperature, alpha, out int rows, out int cols, out int k);

        if (!IsDeviceEngine
            && !IsDeviceResident(studentLogits)
            && !IsDeviceResident(teacherTopProbs)
            && !IsDeviceResident(teacherTopIndices)
            && (trueTargets is null || !IsDeviceResident(trueTargets))
            && (trueTargetIndices is null || !IsDeviceResident(trueTargetIndices)))
        {
            ValidateHostSparseTopIndices(teacherTopIndices, rows, cols, k);
            if (trueTargetIndices is not null)
                ValidateHostTargetIndices(trueTargetIndices, rows, cols);

            if (typeof(T) == typeof(float))
            {
                return (Tensor<T>)(object)ExecuteSparseDistillationCpuFloat(
                    (Tensor<float>)(object)studentLogits,
                    (Tensor<float>)(object)teacherTopProbs,
                    teacherTopIndices,
                    trueTargets is null ? null : (Tensor<float>)(object)trueTargets,
                    trueTargetIndices,
                    rows,
                    cols,
                    k,
                    temperature,
                    alpha);
            }

            if (typeof(T) == typeof(double))
            {
                return (Tensor<T>)(object)ExecuteSparseDistillationCpuDouble(
                    (Tensor<double>)(object)studentLogits,
                    (Tensor<double>)(object)teacherTopProbs,
                    teacherTopIndices,
                    trueTargets is null ? null : (Tensor<double>)(object)trueTargets,
                    trueTargetIndices,
                    rows,
                    cols,
                    k,
                    temperature,
                    alpha);
            }
        }

        return SparseTopKTailDistillationLossDecomposed(
            this, studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha);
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
        {
            return TemperatureSoftmaxTopKDecomposed(this, logits, temperature, k);
        }

        if (!IsDeviceEngine && !IsDeviceResident(logits))
        {
            if (typeof(T) == typeof(float))
            {
                var (probsF, idxF) = ExecuteTemperatureSoftmaxTopKCpuFloat(
                    (Tensor<float>)(object)logits, rows, cols, k, temperature, outShape);
                return ((Tensor<T>)(object)probsF, idxF);
            }

            if (typeof(T) == typeof(double))
            {
                var (probsD, idxD) = ExecuteTemperatureSoftmaxTopKCpuDouble(
                    (Tensor<double>)(object)logits, rows, cols, k, temperature, outShape);
                return ((Tensor<T>)(object)probsD, idxD);
            }
        }

        return TemperatureSoftmaxTopKDecomposed(this, logits, temperature, k);
    }

    // =====================================================================
    // Shared validation & decomposed reference implementations
    // =====================================================================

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

        bool shapeMatches = teacherTopProbs.Length == rows * k
            && ((teacherTopProbs.Rank == 2 && teacherTopProbs._shape[0] == rows)
                || (teacherTopProbs.Rank == studentLogits.Rank && LeadingDimensionsMatch(studentLogits._shape, teacherTopProbs._shape, studentLogits.Rank - 1)));
        if (!shapeMatches)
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
        if (!(temperature > 0.0) || double.IsInfinity(temperature))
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

        if (!(temperature > 0.0) || double.IsInfinity(temperature))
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

        if (trueTargetIndices is not null)
        {
            bool validIdxShape = trueTargetIndices.Length == rows
                && ((trueTargetIndices.Rank == 1 && trueTargetIndices._shape[0] == rows)
                    || (trueTargetIndices.Rank == studentLogits.Rank - 1
                        && LeadingDimensionsMatch(studentLogits._shape, trueTargetIndices._shape, studentLogits.Rank - 1)));
            if (!validIdxShape)
            {
                throw new ArgumentException(
                    $"trueTargetIndices shape [{string.Join(", ", trueTargetIndices._shape)}] must match leading dimensions of studentLogits [{string.Join(", ", studentLogits._shape)}].",
                    nameof(trueTargetIndices));
            }
        }
    }

    private static bool LeadingDimensionsMatch(int[] a, int[] b, int count)
    {
        for (int i = 0; i < count; i++)
        {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    private static void ValidateHostTargetIndices(Tensor<int> targetIndices, int rows, int cols)
    {
        var contig = targetIndices.IsContiguous ? targetIndices : targetIndices.Contiguous();
        var span = contig.AsSpan();
        for (int r = 0; r < rows; r++)
        {
            int idx = span[r];
            if (idx >= cols)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(targetIndices),
                    $"Target class index {idx} at row {r} exceeds vocabulary size {cols}.");
            }
        }
    }

    private static void ValidateHostSparseTopIndices(Tensor<int> topIndices, int rows, int cols, int k)
    {
        var contig = topIndices.IsContiguous ? topIndices : topIndices.Contiguous();
        var span = contig.AsSpan();
        int[]? stamps = k > 16 ? ArrayPool<int>.Shared.Rent(cols) : null;
        try
        {
            if (stamps is not null)
                Array.Clear(stamps, 0, cols);

            for (int r = 0; r < rows; r++)
            {
                int baseIdx = r * k;
                if (stamps is null)
                {
                    for (int j = 0; j < k; j++)
                    {
                        int c = span[baseIdx + j];
                        if ((uint)c >= (uint)cols)
                        {
                            throw new ArgumentOutOfRangeException(
                                nameof(topIndices),
                                $"Top-K index {c} at row {r}, slot {j} must lie within [0, {cols}).");
                        }
                        for (int m = 0; m < j; m++)
                        {
                            if (span[baseIdx + m] == c)
                                throw new ArgumentException($"Each row of teacherTopIndices must contain distinct class indices (duplicate {c} at row {r}).", nameof(topIndices));
                        }
                    }
                }
                else
                {
                    int token = r + 1;
                    for (int j = 0; j < k; j++)
                    {
                        int c = span[baseIdx + j];
                        if ((uint)c >= (uint)cols)
                        {
                            throw new ArgumentOutOfRangeException(
                                nameof(topIndices),
                                $"Top-K index {c} at row {r}, slot {j} must lie within [0, {cols}).");
                        }
                        if (stamps[c] == token)
                            throw new ArgumentException($"Each row of teacherTopIndices must contain distinct class indices (duplicate {c} at row {r}).", nameof(topIndices));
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

    internal static Tensor<T> DistillationKlCrossEntropyDecomposed<T>(
        IEngine engine,
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int classAxis = studentLogits.Rank - 1;
        int cols = studentLogits._shape[classAxis];
        int rows = studentLogits.Length / cols;
        var allAxes = Enumerable.Range(0, studentLogits.Rank).ToArray();

        T invTemp = numOps.FromDouble(1.0 / temperature);
        var stuLogSoft = engine.TensorLogSoftmax(engine.TensorMultiplyScalar(studentLogits, invTemp), classAxis);
        var teaLogSoft = engine.TensorLogSoftmax(engine.TensorMultiplyScalar(teacherLogits, invTemp), classAxis);
        var teaSoft = engine.TensorExp(teaLogSoft);
        var klTerms = engine.TensorMultiply(teaSoft, engine.TensorSubtract(teaLogSoft, stuLogSoft));
        var softSum = engine.ReduceSum(klTerms, allAxes, keepDims: false);
        var softLoss = engine.TensorMultiplyScalar(softSum, numOps.FromDouble(temperature * temperature / rows));

        bool hasLabels = (trueTargets is not null || trueTargetIndices is not null) && alpha > 0.0;
        if (!hasLabels)
            return softLoss;

        Tensor<T> denseLabels = trueTargets ?? BuildDenseTargetsFromIndices<T>(trueTargetIndices, studentLogits._shape, rows, cols);
        var stuHardLog = engine.TensorLogSoftmax(studentLogits, classAxis);
        var hardTerms = engine.TensorNegate(engine.TensorMultiply(denseLabels, stuHardLog));
        var hardSum = engine.ReduceSum(hardTerms, allAxes, keepDims: false);
        var hardLoss = engine.TensorMultiplyScalar(hardSum, numOps.FromDouble(1.0 / rows));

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
        double alpha)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int cols = studentLogits._shape[studentLogits.Rank - 1];
        int rows = studentLogits.Length / cols;
        int k = teacherTopProbs._shape[teacherTopProbs.Rank - 1];

        var stu2D = studentLogits.Rank == 2 ? studentLogits : engine.Reshape(studentLogits, new[] { rows, cols });
        var qTop = teacherTopProbs.Rank == 2 ? teacherTopProbs : engine.Reshape(teacherTopProbs, new[] { rows, k });
        var idx2D = teacherTopIndices.Rank == 2 ? teacherTopIndices : engine.Reshape(teacherTopIndices, new[] { rows, k });

        T invTemp = numOps.FromDouble(1.0 / temperature);
        var lsm = engine.TensorLogSoftmax(engine.TensorMultiplyScalar(stu2D, invTemp), 1);

        var rowOffsets = engine.TensorBroadcastTo(
            engine.Reshape(engine.TensorArange<int>(0, rows * cols, cols), new[] { rows, 1 }),
            new[] { rows, k });
        var flatIdx = engine.Reshape(engine.TensorAdd(rowOffsets, idx2D), new[] { rows * k });
        var stuTopLog = engine.Reshape(
            engine.TensorGather(engine.Reshape(lsm, new[] { rows * cols }), flatIdx, 0),
            new[] { rows, k });

        var zeroTop = Tensor<T>.CreateDefault(new[] { rows, k }, numOps.Zero);
        var oneTop = Tensor<T>.CreateDefault(new[] { rows, k }, numOps.One);
        var posTopMask = engine.TensorGreaterThan(qTop, zeroTop);
        var qTopSafe = BlendMask(engine, numOps, posTopMask, qTop, oneTop);
        var topKl = engine.TensorMultiply(qTop, engine.TensorSubtract(engine.TensorLog(qTopSafe), stuTopLog));
        var sumTopKl = engine.ReduceSum(topKl, new[] { 1 }, keepDims: true);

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

            var isTopBinary = BuildBinaryTopMask<T>(engine, numOps, flatIdx, rows, cols, k);
            var logTailStu = ComputeUnselectedTailLogProb(engine, numOps, lsm, isTopBinary, rows, cols);

            var posTailMask = engine.TensorGreaterThan(qTail, zeroRow);
            var qTailSafe = BlendMask(engine, numOps, posTailMask, qTail, oneRow);
            var tailKl = engine.TensorMultiply(qTail, engine.TensorSubtract(engine.TensorLog(qTailSafe), logTailStu));
            rowKl = engine.TensorAdd(sumTopKl, tailKl);
        }

        var softSum = engine.ReduceSum(rowKl, new[] { 0, 1 }, keepDims: false);
        var softLoss = engine.TensorMultiplyScalar(softSum, numOps.FromDouble(temperature * temperature / rows));

        bool hasLabels = (trueTargets is not null || trueTargetIndices is not null) && alpha > 0.0;
        if (!hasLabels)
            return softLoss;

        Tensor<T> denseLabels = trueTargets is not null
            ? (trueTargets.Rank == 2 ? trueTargets : engine.Reshape(trueTargets, new[] { rows, cols }))
            : BuildDenseTargetsFromIndices<T>(trueTargetIndices, new[] { rows, cols }, rows, cols);
        var stuHardLog = engine.TensorLogSoftmax(stu2D, 1);
        var hardTerms = engine.TensorNegate(engine.TensorMultiply(denseLabels, stuHardLog));
        var hardSum = engine.ReduceSum(hardTerms, new[] { 0, 1 }, keepDims: false);
        var hardLoss = engine.TensorMultiplyScalar(hardSum, numOps.FromDouble(1.0 / rows));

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
        var scaled = engine.TensorMultiplyScalar(logits, numOps.FromDouble(1.0 / temperature));
        var probs = engine.Softmax(scaled, classAxis);
        var topProbs = engine.TensorTopK(probs, k, classAxis, out var topIndices);
        return (topProbs, topIndices);
    }

    private static Tensor<T> BlendMask<T>(
        IEngine engine,
        Interfaces.INumericOperations<T> numOps,
        Tensor<T> unitMask,
        Tensor<T> whenOne,
        Tensor<T> whenZero)
    {
        var oneMinus = engine.TensorAddScalar(engine.TensorNegate(unitMask), numOps.One);
        return engine.TensorAdd(
            engine.TensorMultiply(unitMask, whenOne),
            engine.TensorMultiply(oneMinus, whenZero));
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
        var tailMask = engine.TensorAddScalar(engine.TensorNegate(isTopBinary), numOps.One);
        var minLsm = engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(lsm), new[] { 1 }, keepDims: true));
        var belowMin = engine.TensorBroadcastTo(engine.TensorAddScalar(minLsm, numOps.FromDouble(-1.0)), new[] { rows, cols });
        var lsmForMax = BlendMask(engine, numOps, isTopBinary, belowMin, lsm);
        var maxTailLog = engine.ReduceMax(lsmForMax, new[] { 1 }, keepDims: true);
        var shifted = engine.TensorSubtract(lsmForMax, engine.TensorBroadcastTo(maxTailLog, new[] { rows, cols }));
        var tailExp = engine.TensorMultiply(tailMask, engine.TensorExp(shifted));
        var sumTailExp = engine.ReduceSum(tailExp, new[] { 1 }, keepDims: true);
        return engine.TensorAdd(maxTailLog, engine.TensorLog(sumTailExp));
    }

    private static Tensor<T> BuildDenseTargetsFromIndices<T>(
        Tensor<int>? targetIndices,
        int[] shape,
        int rows,
        int cols)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var data = new T[rows * cols];
        if (targetIndices is null)
            return new Tensor<T>(data, (int[])shape.Clone());

        var contig = targetIndices.IsContiguous ? targetIndices : targetIndices.Contiguous();
        var span = contig.AsSpan();
        T one = numOps.One;
        for (int r = 0; r < rows; r++)
        {
            int y = span[r];
            if (y >= 0 && y < cols)
                data[r * cols + y] = one;
        }
        return new Tensor<T>(data, (int[])shape.Clone());
    }

    // =====================================================================
    // Fused CPU float32 implementations (SIMD + ParallelForOrSerial)
    // =====================================================================

    internal sealed class FullDistillationFloatState
    {
        public FullDistillationFloatState(int rows, int cols, double temperature, double alpha, bool hasDenseTargets, Tensor<int>? targetIndices)
        {
            Rows = rows;
            Cols = cols;
            Temperature = temperature;
            Alpha = alpha;
            HasDenseTargets = hasDenseTargets;
            TargetIndices = targetIndices;
            RowStats = new float[rows * 4];
        }

        public int Rows { get; }
        public int Cols { get; }
        public double Temperature { get; }
        public double Alpha { get; }
        public bool HasDenseTargets { get; }
        public Tensor<int>? TargetIndices { get; }
        public float[] RowStats { get; }
    }

    private Tensor<float> ExecuteFullDistillationCpuFloat(
        Tensor<float> studentLogits,
        Tensor<float> teacherLogits,
        Tensor<float>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols,
        double temperature,
        double alpha)
    {
        bool hasDense = trueTargets is not null;
        var state = new FullDistillationFloatState(rows, cols, temperature, alpha, hasDense, trueTargetIndices);

        if (GraphMode.IsActive)
        {
            if (GraphMode.Current is not { } scope || !scope.BindEngine(this))
                return DistillationKlCrossEntropyDecomposed(this, studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha);

            var inputs = hasDense && trueTargets is not null
                ? new[]
                {
                    studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous(),
                    teacherLogits.IsContiguous ? teacherLogits : teacherLogits.Contiguous(),
                    trueTargets.IsContiguous ? trueTargets : trueTargets.Contiguous()
                }
                : new[]
                {
                    studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous(),
                    teacherLogits.IsContiguous ? teacherLogits : teacherLogits.Contiguous()
                };

            return scope.RecordVariadic(
                LazyNodeType.Custom,
                "DistillationKlCrossEntropy",
                inputs,
                Array.Empty<int>(),
                (eng, output) =>
                {
                    var denseArg = inputs.Length > 2 ? inputs[2] : null;
                    if (state.TargetIndices is { } liveIdx)
                        ValidateHostTargetIndices(liveIdx, state.Rows, state.Cols);
                    float loss = FullDistillationForwardFloat(inputs[0], inputs[1], denseArg, state.TargetIndices, state);
                    WriteScalarFloatInto(eng, loss, output);
                },
                FullDistillationBackwardFloat,
                new object[] { state });
        }

        var sContig = studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous();
        var tContig = teacherLogits.IsContiguous ? teacherLogits : teacherLogits.Contiguous();
        var dContig = trueTargets is null ? null : (trueTargets.IsContiguous ? trueTargets : trueTargets.Contiguous());

        // Snapshot mutable index tensor when recording on an eager tape so post-forward edits do not corrupt backward.
        if (DifferentiableOps.IsRecording<float>() && trueTargetIndices is not null)
        {
            state = new FullDistillationFloatState(
                rows, cols, temperature, alpha, hasDense,
                new Tensor<int>(trueTargetIndices.ToArray(), (int[])trueTargetIndices._shape.Clone()));
        }

        float lossVal = FullDistillationForwardFloat(sContig, tContig, dContig, state.TargetIndices, state);
        var result = new Tensor<float>(new[] { lossVal }, Array.Empty<int>());
        var tapeInputs = trueTargets is not null
            ? new[] { studentLogits, teacherLogits, trueTargets }
            : new[] { studentLogits, teacherLogits };
        DifferentiableOps.RecordIfActive("DistillationKlCrossEntropy", result, tapeInputs, FullDistillationBackwardFloat, new object[] { state });
        return result;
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

    private static float FullDistillationForwardFloat(
        Tensor<float> studentLogits,
        Tensor<float> teacherLogits,
        Tensor<float>? trueTargets,
        Tensor<int>? targetIndices,
        FullDistillationFloatState state)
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
        {
            var contigIdx = targetIndices.IsContiguous ? targetIndices : targetIndices.Contiguous();
            idxArr = contigIdx.GetDataArray();
            idxOff = 0;
        }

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

            float maxS = SimdRowMax(zs, so, cols);
            float maxT = SimdRowMax(zt, to, cols);
            float maxST = maxS * invTemp;
            float maxTT = maxT * invTemp;

            Span<float> tileST = stackalloc float[SimdExpTileSize];
            Span<float> tileTT = stackalloc float[SimdExpTileSize];
            Span<float> tileS1 = stackalloc float[SimdExpTileSize];

            float sumST = 0f;
            float sumTT = 0f;
            float sumS1 = 0f;

            for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
            {
                int len = Math.Min(SimdExpTileSize, cols - c0);
                var sST = tileST.Slice(0, len);
                var sTT = tileTT.Slice(0, len);
                for (int i = 0; i < len; i++)
                {
                    float sv = zs[so + c0 + i];
                    sST[i] = sv * invTemp - maxST;
                    sTT[i] = zt[to + c0 + i] * invTemp - maxTT;
                }
                Simd.SimdKernels.Exp(sST, sST);
                Simd.SimdKernels.Exp(sTT, sTT);
                sumST += SimdSpanSum(sST);
                sumTT += SimdSpanSum(sTT);

                if (hasLabels)
                {
                    var sS1 = tileS1.Slice(0, len);
                    for (int i = 0; i < len; i++)
                        sS1[i] = zs[so + c0 + i] - maxS;
                    Simd.SimdKernels.Exp(sS1, sS1);
                    sumS1 += SimdSpanSum(sS1);
                }
            }

            float lseST = maxST + (float)Math.Log(sumST);
            float lseTT = maxTT + (float)Math.Log(sumTT);
            float lseS1 = hasLabels ? maxS + (float)Math.Log(sumS1) : 0f;

            float klRow = 0f;
            float hardRow = 0f;
            int doff = denseOff + r * cols;

            for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
            {
                int len = Math.Min(SimdExpTileSize, cols - c0);
                var sTT = tileTT.Slice(0, len);
                for (int i = 0; i < len; i++)
                    sTT[i] = zt[to + c0 + i] * invTemp - lseTT;
                Simd.SimdKernels.Exp(sTT, sTT);

                for (int i = 0; i < len; i++)
                {
                    float pT = sTT[i];
                    if (pT > 0f)
                    {
                        float u = zt[to + c0 + i] * invTemp - lseTT;
                        float v = zs[so + c0 + i] * invTemp - lseST;
                        klRow += pT * (u - v);
                    }
                    if (hasLabels && dense is not null)
                    {
                        float tv = dense[doff + c0 + i];
                        if (tv != 0f)
                            hardRow -= tv * (zs[so + c0 + i] - lseS1);
                    }
                }
            }

            if (hasLabels && idxArr is not null)
            {
                int y = idxArr[idxOff + r];
                if (y >= 0 && y < cols)
                    hardRow = -(zs[so + y] - lseS1);
            }

            float rowTotal = softWeight * (klRow * tempSq) + alpha * hardRow;
            int stBase = r * 4;
            stats[stBase] = lseST;
            stats[stBase + 1] = lseTT;
            stats[stBase + 2] = lseS1;
            stats[stBase + 3] = rowTotal;
        }, deterministicSafe: true);

        double total = 0.0;
        for (int r = 0; r < rows; r++)
            total += stats[r * 4 + 3];
        return (float)(total / rows);
    }

    // The create-graph composites live in their own methods, entered only under CreatesGraph, so a first-order backward
    // allocates no closure for them.
    private static bool FullDistillationBackwardCreateGraph<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads,
        Tensor<T> student, Tensor<T> teacher, Tensor<T>? denseTargets, Tensor<int>? targetIndices, double temperature, double alpha)
        => BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => DistillationKlCrossEntropyDecomposed(e, student, teacher, denseTargets, targetIndices, temperature, alpha));

    private static bool SparseDistillationBackwardCreateGraph<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads,
        Tensor<T> student, Tensor<T> topProbs, Tensor<int> topIndices, Tensor<T>? denseTargets, Tensor<int>? targetIndices,
        double temperature, double alpha)
        => BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => SparseTopKTailDistillationLossDecomposed(e, student, topProbs, topIndices, denseTargets, targetIndices, temperature, alpha));

    private static void FullDistillationBackwardFloat(
        Tensor<float> gradOutput,
        Tensor<float>[] inputs,
        Tensor<float> output,
        object[] savedState,
        IEngine engine,
        Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        var state = (FullDistillationFloatState)savedState[0];
        var student = inputs[0];
        var teacher = inputs[1];
        var denseTargets = inputs.Length > 2 ? inputs[2] : null;

        if (BackwardFunctions<float>.CreatesGraph
            && FullDistillationBackwardCreateGraph(gradOutput, inputs, engine, grads, student, teacher, denseTargets,
                state.TargetIndices, state.Temperature, state.Alpha))
        {
            return;
        }

        bool needStudent = DifferentiableOps.IsGradientRequired(student);
        bool needTeacher = DifferentiableOps.IsGradientRequired(teacher);
        bool needTargets = denseTargets is not null && state.Alpha > 0.0 && DifferentiableOps.IsGradientRequired(denseTargets);
        if (!needStudent && !needTeacher && !needTargets)
            return;

        var zsTensor = student.IsContiguous ? student : student.Contiguous();
        var ztTensor = teacher.IsContiguous ? teacher : teacher.Contiguous();
        var dtTensor = denseTargets is null ? null : (denseTargets.IsContiguous ? denseTargets : denseTargets.Contiguous());

        var g = ReadableBacking(gradOutput, out int gOff);
        int rows = state.Rows;
        int cols = state.Cols;
        float upstream = g[gOff] / rows;
        float temp = (float)state.Temperature;
        float invTemp = 1f / temp;
        bool hasLabels = (dtTensor is not null || state.TargetIndices is not null) && state.Alpha > 0.0;
        float alpha = hasLabels ? (float)state.Alpha : 0f;
        float softWeight = hasLabels ? (float)(1.0 - state.Alpha) : 1f;

        var zs = ReadableBacking(zsTensor, out int zsOff);
        var zt = ReadableBacking(ztTensor, out int ztOff);
        float[]? dense = null;
        int denseOff = 0;
        if (dtTensor is not null)
            dense = ReadableBacking(dtTensor, out denseOff);

        int[]? idxArr = null;
        if (state.TargetIndices is { } tIdx)
        {
            var contigIdx = tIdx.IsContiguous ? tIdx : tIdx.Contiguous();
            idxArr = contigIdx.GetDataArray();
        }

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

        CpuParallelSettings.ParallelForOrSerial(0, rows, 6L * rows * cols, r =>
        {
            int so = zsOff + r * cols;
            int to = ztOff + r * cols;
            int stBase = r * 4;
            float lseST = stats[stBase];
            float lseTT = stats[stBase + 1];
            float lseS1 = stats[stBase + 2];

            float rowTargetSum = 0f;
            if (hasLabels && dense is not null && dS.Array is not null)
            {
                int doff = denseOff + r * cols;
                for (int c = 0; c < cols; c++)
                    rowTargetSum += dense[doff + c];
            }

            float rowKl = 0f;
            if (dT.Array is not null)
            {
                Span<float> klTile = stackalloc float[SimdExpTileSize];
                for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
                {
                    int len = Math.Min(SimdExpTileSize, cols - c0);
                    var s = klTile.Slice(0, len);
                    for (int i = 0; i < len; i++)
                        s[i] = zt[to + c0 + i] * invTemp - lseTT;
                    Simd.SimdKernels.Exp(s, s);
                    for (int i = 0; i < len; i++)
                    {
                        float pT = s[i];
                        if (pT > 0f)
                        {
                            float u = zt[to + c0 + i] * invTemp - lseTT;
                            float v = zs[so + c0 + i] * invTemp - lseST;
                            rowKl += pT * (u - v);
                        }
                    }
                }
            }

            int validIdx = -1;
            if (hasLabels && idxArr is not null)
            {
                int y = idxArr[r];
                if (y >= 0 && y < cols) validIdx = y;
            }

            Span<float> pSTTile = stackalloc float[SimdExpTileSize];
            Span<float> pTTTile = stackalloc float[SimdExpTileSize];
            Span<float> pS1Tile = stackalloc float[SimdExpTileSize];

            float softScale = upstream * softWeight * temp;
            float hardScale = upstream * alpha;

            for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
            {
                int len = Math.Min(SimdExpTileSize, cols - c0);
                var sTT = pTTTile.Slice(0, len);
                for (int i = 0; i < len; i++)
                    sTT[i] = zt[to + c0 + i] * invTemp - lseTT;
                Simd.SimdKernels.Exp(sTT, sTT);

                if (dS.Array is { } dsArr)
                {
                    var sST = pSTTile.Slice(0, len);
                    for (int i = 0; i < len; i++)
                        sST[i] = zs[so + c0 + i] * invTemp - lseST;
                    Simd.SimdKernels.Exp(sST, sST);

                    var sS1 = pS1Tile.Slice(0, len);
                    if (hasLabels && (dense is not null || validIdx >= 0))
                    {
                        for (int i = 0; i < len; i++)
                            sS1[i] = zs[so + c0 + i] - lseS1;
                        Simd.SimdKernels.Exp(sS1, sS1);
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
                        float u = zt[to + c0 + i] * invTemp - lseTT;
                        float v = zs[so + c0 + i] * invTemp - lseST;
                        float gradVal = softScale * sTT[i] * ((u - v) - rowKl);
                        dtArr[outOff + i] = dT.Overwrite ? gradVal : dtArr[outOff + i] + gradVal;
                    }
                }

                if (dY.Array is { } dyArr)
                {
                    int outOff = dY.Offset + r * cols + c0;
                    for (int i = 0; i < len; i++)
                    {
                        float gradVal = -hardScale * (zs[so + c0 + i] - lseS1);
                        dyArr[outOff + i] = dY.Overwrite ? gradVal : dyArr[outOff + i] + gradVal;
                    }
                }
            }
        }, deterministicSafe: true);

        dS.Commit(grads, student, engine);
        dT.Commit(grads, teacher, engine);
        if (denseTargets is not null)
            dY.Commit(grads, denseTargets, engine);
    }

    // =====================================================================
    // Sparse Top-K + Tail-Bucket CPU float32 implementation
    // =====================================================================

    internal sealed class SparseDistillationFloatState
    {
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
            RowStats = new float[rows * 6];
        }

        public int Rows { get; }
        public int Cols { get; }
        public int K { get; }
        public double Temperature { get; }
        public double Alpha { get; }
        public bool HasDenseTargets { get; }
        public Tensor<int> TopIndices { get; }
        public Tensor<int>? TargetIndices { get; }
        public float[] RowStats { get; }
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
        double alpha)
    {
        bool hasDense = trueTargets is not null;
        var state = new SparseDistillationFloatState(rows, cols, k, temperature, alpha, hasDense, teacherTopIndices, trueTargetIndices);

        if (GraphMode.IsActive)
        {
            if (GraphMode.Current is not { } scope || !scope.BindEngine(this))
            {
                return SparseTopKTailDistillationLossDecomposed(
                    this, studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha);
            }

            var inputs = hasDense && trueTargets is not null
                ? new[]
                {
                    studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous(),
                    teacherTopProbs.IsContiguous ? teacherTopProbs : teacherTopProbs.Contiguous(),
                    trueTargets.IsContiguous ? trueTargets : trueTargets.Contiguous()
                }
                : new[]
                {
                    studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous(),
                    teacherTopProbs.IsContiguous ? teacherTopProbs : teacherTopProbs.Contiguous()
                };

            return scope.RecordVariadic(
                LazyNodeType.Custom,
                "SparseTopKTailDistillationLoss",
                inputs,
                Array.Empty<int>(),
                (eng, output) =>
                {
                    ValidateHostSparseTopIndices(state.TopIndices, state.Rows, state.Cols, state.K);
                    if (state.TargetIndices is { } liveIdx)
                        ValidateHostTargetIndices(liveIdx, state.Rows, state.Cols);
                    var denseArg = inputs.Length > 2 ? inputs[2] : null;
                    float loss = SparseDistillationForwardFloat(inputs[0], inputs[1], state.TopIndices, denseArg, state.TargetIndices, state);
                    WriteScalarFloatInto(eng, loss, output);
                },
                SparseDistillationBackwardFloat,
                new object[] { state });
        }

        var sContig = studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous();
        var qContig = teacherTopProbs.IsContiguous ? teacherTopProbs : teacherTopProbs.Contiguous();
        var dContig = trueTargets is null ? null : (trueTargets.IsContiguous ? trueTargets : trueTargets.Contiguous());

        if (DifferentiableOps.IsRecording<float>())
        {
            var snapTop = new Tensor<int>(teacherTopIndices.ToArray(), (int[])teacherTopIndices._shape.Clone());
            var snapTgt = trueTargetIndices is null ? null : new Tensor<int>(trueTargetIndices.ToArray(), (int[])trueTargetIndices._shape.Clone());
            state = new SparseDistillationFloatState(rows, cols, k, temperature, alpha, hasDense, snapTop, snapTgt);
        }

        float lossVal = SparseDistillationForwardFloat(sContig, qContig, state.TopIndices, dContig, state.TargetIndices, state);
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
        SparseDistillationFloatState state)
    {
        var zs = ReadableBacking(studentLogits, out int zsOff);
        var qTop = ReadableBacking(teacherTopProbs, out int qOff);
        var topIdxContig = teacherTopIndices.IsContiguous ? teacherTopIndices : teacherTopIndices.Contiguous();
        var topIdx = topIdxContig.GetDataArray();

        float[]? dense = null;
        int denseOff = 0;
        if (trueTargets is not null)
            dense = ReadableBacking(trueTargets, out denseOff);

        int[]? tgtIdx = null;
        if (targetIndices is not null)
        {
            var contigTgt = targetIndices.IsContiguous ? targetIndices : targetIndices.Contiguous();
            tgtIdx = contigTgt.GetDataArray();
        }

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
            int io = r * k;

            float maxS = SimdRowMax(zs, so, cols);
            float maxST = maxS * invTemp;

            Span<float> tileST = stackalloc float[SimdExpTileSize];
            Span<float> tileS1 = stackalloc float[SimdExpTileSize];
            float sumST = 0f;
            float sumS1 = 0f;

            for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
            {
                int len = Math.Min(SimdExpTileSize, cols - c0);
                var sST = tileST.Slice(0, len);
                for (int i = 0; i < len; i++)
                    sST[i] = zs[so + c0 + i] * invTemp - maxST;
                Simd.SimdKernels.Exp(sST, sST);
                sumST += SimdSpanSum(sST);

                if (hasLabels)
                {
                    var sS1 = tileS1.Slice(0, len);
                    for (int i = 0; i < len; i++)
                        sS1[i] = zs[so + c0 + i] - maxS;
                    Simd.SimdKernels.Exp(sS1, sS1);
                    sumS1 += SimdSpanSum(sS1);
                }
            }

            float lseST = maxST + (float)Math.Log(sumST);
            float lseS1 = hasLabels ? maxS + (float)Math.Log(sumS1) : 0f;

            float mTeacher = 0f;
            float sTop = 0f;
            float sumTopKl = 0f;
            for (int j = 0; j < k; j++)
            {
                int idx = topIdx[io + j];
                float q = qTop[qo + j];
                float stuLog = zs[so + idx] * invTemp - lseST;
                mTeacher += q;
                sTop += (float)Math.Exp(stuLog);
                if (q > 0f)
                    sumTopKl += q * ((float)Math.Log(q) - stuLog);
            }

            float qTail = 0f;
            float logSTail = float.NegativeInfinity;
            float rowKl = sumTopKl;

            if (k < cols)
            {
                qTail = Math.Max(0f, 1f - mTeacher);
                float fastTail = 1f - sTop;
                if (fastTail > SparseTailFastThresholdFloat)
                {
                    logSTail = (float)Math.Log(fastTail);
                }
                else
                {
                    logSTail = ComputeExactTailLseFloat(zs, so, cols, topIdx, io, k, invTemp, lseST);
                }

                if (qTail > 0f)
                    rowKl += qTail * ((float)Math.Log(qTail) - logSTail);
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
                        if (tv != 0f)
                            hardRow -= tv * (zs[so + c] - lseS1);
                    }
                }
                else if (tgtIdx is not null)
                {
                    int y = tgtIdx[r];
                    if (y >= 0 && y < cols)
                        hardRow = -(zs[so + y] - lseS1);
                }
            }

            float rowTotal = softWeight * (rowKl * tempSq) + alpha * hardRow;
            int stBase = r * 6;
            stats[stBase] = lseST;
            stats[stBase + 1] = lseS1;
            stats[stBase + 2] = mTeacher;
            stats[stBase + 3] = qTail;
            stats[stBase + 4] = logSTail;
            stats[stBase + 5] = rowTotal;
        }, deterministicSafe: true);

        double total = 0.0;
        for (int r = 0; r < rows; r++)
            total += stats[r * 6 + 5];
        return (float)(total / rows);
    }

    private static float ComputeExactTailLseFloat(
        float[] zs, int so, int cols, int[] topIdx, int io, int k, float invTemp, float lseST)
    {
        byte[] rentedMask = ArrayPool<byte>.Shared.Rent(cols);
        try
        {
            Array.Clear(rentedMask, 0, cols);
            for (int j = 0; j < k; j++)
                rentedMask[topIdx[io + j]] = 1;

            float maxTailLog = float.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                if (rentedMask[c] != 0) continue;
                float l = zs[so + c] * invTemp - lseST;
                if (float.IsNaN(l)) return float.NaN;
                if (l > maxTailLog) maxTailLog = l;
            }

            if (float.IsNegativeInfinity(maxTailLog))
                return float.NegativeInfinity;

            double sumTailExp = 0.0;
            for (int c = 0; c < cols; c++)
            {
                if (rentedMask[c] != 0) continue;
                float l = zs[so + c] * invTemp - lseST;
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
        var student = inputs[0];
        var topProbs = inputs[1];
        var denseTargets = inputs.Length > 2 ? inputs[2] : null;

        if (BackwardFunctions<float>.CreatesGraph
            && SparseDistillationBackwardCreateGraph(gradOutput, inputs, engine, grads, student, topProbs, state.TopIndices,
                denseTargets, state.TargetIndices, state.Temperature, state.Alpha))
        {
            return;
        }

        bool needStudent = DifferentiableOps.IsGradientRequired(student);
        bool needTopProbs = DifferentiableOps.IsGradientRequired(topProbs);
        bool needTargets = denseTargets is not null && state.Alpha > 0.0 && DifferentiableOps.IsGradientRequired(denseTargets);
        if (!needStudent && !needTopProbs && !needTargets)
            return;

        var zsTensor = student.IsContiguous ? student : student.Contiguous();
        var qTensor = topProbs.IsContiguous ? topProbs : topProbs.Contiguous();
        var dtTensor = denseTargets is null ? null : (denseTargets.IsContiguous ? denseTargets : denseTargets.Contiguous());
        var topIdxContig = state.TopIndices.IsContiguous ? state.TopIndices : state.TopIndices.Contiguous();
        var topIdx = topIdxContig.GetDataArray();

        var g = ReadableBacking(gradOutput, out int gOff);
        int rows = state.Rows;
        int cols = state.Cols;
        int k = state.K;
        float upstream = g[gOff] / rows;
        float temp = (float)state.Temperature;
        float invTemp = 1f / temp;
        float tempSq = temp * temp;
        bool hasLabels = (dtTensor is not null || state.TargetIndices is not null) && state.Alpha > 0.0;
        float alpha = hasLabels ? (float)state.Alpha : 0f;
        float softWeight = hasLabels ? (float)(1.0 - state.Alpha) : 1f;

        var zs = ReadableBacking(zsTensor, out int zsOff);
        var qTop = ReadableBacking(qTensor, out int qOff);
        float[]? dense = null;
        int denseOff = 0;
        if (dtTensor is not null)
            dense = ReadableBacking(dtTensor, out denseOff);

        int[]? tgtIdx = null;
        if (state.TargetIndices is { } tIdx)
        {
            var contigTgt = tIdx.IsContiguous ? tIdx : tIdx.Contiguous();
            tgtIdx = contigTgt.GetDataArray();
        }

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

        CpuParallelSettings.ParallelForOrSerial(0, rows, 4L * rows * (cols + k), r =>
        {
            int so = zsOff + r * cols;
            int qo = qOff + r * k;
            int io = r * k;
            int stBase = r * 6;
            float lseST = stats[stBase];
            float lseS1 = stats[stBase + 1];
            float mTeacher = stats[stBase + 2];
            float qTail = stats[stBase + 3];
            float logSTail = stats[stBase + 4];
            float totalMass = k == cols ? mTeacher : mTeacher + qTail;
            float softScale = upstream * softWeight * temp;
            float hardScale = upstream * alpha;

            int validIdx = -1;
            if (hasLabels && tgtIdx is not null)
            {
                int y = tgtIdx[r];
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

                    Span<float> pSTTile = stackalloc float[SimdExpTileSize];
                    Span<float> pS1Tile = stackalloc float[SimdExpTileSize];
                    bool activeTail = k < cols && qTail > 0f && !float.IsNegativeInfinity(logSTail);

                    for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
                    {
                        int len = Math.Min(SimdExpTileSize, cols - c0);
                        var sST = pSTTile.Slice(0, len);
                        for (int i = 0; i < len; i++)
                            sST[i] = zs[so + c0 + i] * invTemp - lseST;
                        Simd.SimdKernels.Exp(sST, sST);

                        var sS1 = pS1Tile.Slice(0, len);
                        if (hasLabels && (dense is not null || validIdx >= 0))
                        {
                            for (int i = 0; i < len; i++)
                                sS1[i] = zs[so + c0 + i] - lseS1;
                            Simd.SimdKernels.Exp(sS1, sS1);
                        }

                        int doff = denseOff + r * cols + c0;
                        for (int i = 0; i < len; i++)
                        {
                            float tailTarget = 0f;
                            if (activeTail)
                            {
                                float l = zs[so + c0 + i] * invTemp - lseST;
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

                    // Overwrite Top-K slots with exact top-class soft + hard gradient added to saved prior accumulator.
                    for (int j = 0; j < k; j++)
                    {
                        int c = topIdx[io + j];
                        float pST = (float)Math.Exp(zs[so + c] * invTemp - lseST);
                        float gradVal = softScale * (totalMass * pST - qTop[qo + j]);
                        if (hasLabels)
                        {
                            float pS1 = (float)Math.Exp(zs[so + c] - lseS1);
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
                    float stuLog = zs[so + c] * invTemp - lseST;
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
                    float gradVal = -hardScale * (zs[so + c] - lseS1);
                    dyArr[dyRowOff + c] = dY.Overwrite ? gradVal : dyArr[dyRowOff + c] + gradVal;
                }
            }
        }, deterministicSafe: true);

        dS.Commit(grads, student, engine);
        dQ.Commit(grads, topProbs, engine);
        if (denseTargets is not null)
            dY.Commit(grads, denseTargets, engine);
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

            var topIndices = new Tensor<int>((int[])outShape.Clone());
            var inputContig = logits.IsContiguous ? logits : logits.Contiguous();
            var topProbs = scope.RecordVariadic(
                LazyNodeType.Custom,
                "TemperatureSoftmaxTopK",
                new[] { inputContig },
                outShape,
                (eng, output) =>
                {
                    var probsOut = new float[rows * k];
                    var idxOut = new int[rows * k];
                    var src = inputContig.IsContiguous ? inputContig : inputContig.Contiguous();
                    TemperatureSoftmaxTopKCoreFloat(src, rows, cols, k, (float)temperature, probsOut, idxOut);
                    idxOut.AsSpan().CopyTo(topIndices.AsWritableSpan());
                    topIndices.IncrementVersion();
                    if (output.IsContiguous && output._gpuBuffer is null && !output.HasPendingGpuData)
                    {
                        probsOut.AsSpan().CopyTo(output.AsWritableSpan());
                        output.IncrementVersion();
                    }
                    else
                    {
                        DirectGpuTensorEngine.CopyResultInto(eng, new Tensor<float>(probsOut, (int[])outShape.Clone()), output);
                    }
                },
                null,
                new object[] { temperature, k });
            return (topProbs, topIndices);
        }

        var zContig = logits.IsContiguous ? logits : logits.Contiguous();
        var probsData = new float[rows * k];
        var indicesData = new int[rows * k];
        TemperatureSoftmaxTopKCoreFloat(zContig, rows, cols, k, (float)temperature, probsData, indicesData);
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
            float maxZT = maxZ * invTemp;

            Span<float> tile = stackalloc float[SimdExpTileSize];
            float sumExp = 0f;
            for (int c0 = 0; c0 < cols; c0 += SimdExpTileSize)
            {
                int len = Math.Min(SimdExpTileSize, cols - c0);
                var s = tile.Slice(0, len);
                for (int i = 0; i < len; i++)
                    s[i] = z[zo + c0 + i] * invTemp - maxZT;
                Simd.SimdKernels.Exp(s, s);
                sumExp += SimdSpanSum(s);
            }
            float lse = maxZT + (float)Math.Log(sumExp);

            int outBase = r * k;
            if (k <= 64)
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
                    topProbs[outBase + j] = float.IsNaN(wv) ? wv : (float)Math.Exp(wv * invTemp - lse);
                    topIndices[outBase + j] = ti[j];
                }
            }
            else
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

                    // Extract worst-first from [0..size-1] into output's tail so output[0..k-1] is best-first.
                    for (int end = k - 1; end >= 0; end--)
                    {
                        float wv = heapV[0];
                        int wi = heapI[0];
                        topProbs[outBase + end] = float.IsNaN(wv) ? wv : (float)Math.Exp(wv * invTemp - lse);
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
        }, deterministicSafe: true);
    }

    private static bool TopKBeforeFloat(float va, int ia, float vb, int ib)
    {
        bool na = float.IsNaN(va);
        bool nb = float.IsNaN(vb);
        if (na != nb) return na;
        if (!na && va != vb) return va > vb;
        return ia < ib;
    }

    private static void SiftDownWorstFirstFloat(float[] hv, int[] hi, int root, int count)
    {
        while (true)
        {
            int left = (root << 1) + 1;
            if (left >= count) break;
            int worst = root;
            // Child is worse than current worst if current worst comes BEFORE child.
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

    internal sealed class FullDistillationDoubleState
    {
        public FullDistillationDoubleState(int rows, int cols, double temperature, double alpha, bool hasDenseTargets, Tensor<int>? targetIndices)
        {
            Rows = rows;
            Cols = cols;
            Temperature = temperature;
            Alpha = alpha;
            HasDenseTargets = hasDenseTargets;
            TargetIndices = targetIndices;
            RowStats = new double[rows * 4];
        }

        public int Rows { get; }
        public int Cols { get; }
        public double Temperature { get; }
        public double Alpha { get; }
        public bool HasDenseTargets { get; }
        public Tensor<int>? TargetIndices { get; }
        public double[] RowStats { get; }
    }

    private Tensor<double> ExecuteFullDistillationCpuDouble(
        Tensor<double> studentLogits,
        Tensor<double> teacherLogits,
        Tensor<double>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols,
        double temperature,
        double alpha)
    {
        bool hasDense = trueTargets is not null;
        var state = new FullDistillationDoubleState(rows, cols, temperature, alpha, hasDense, trueTargetIndices);

        if (GraphMode.IsActive)
        {
            if (GraphMode.Current is not { } scope || !scope.BindEngine(this))
                return DistillationKlCrossEntropyDecomposed(this, studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha);

            var inputs = hasDense && trueTargets is not null
                ? new[]
                {
                    studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous(),
                    teacherLogits.IsContiguous ? teacherLogits : teacherLogits.Contiguous(),
                    trueTargets.IsContiguous ? trueTargets : trueTargets.Contiguous()
                }
                : new[]
                {
                    studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous(),
                    teacherLogits.IsContiguous ? teacherLogits : teacherLogits.Contiguous()
                };

            return scope.RecordVariadic(
                LazyNodeType.Custom,
                "DistillationKlCrossEntropy",
                inputs,
                Array.Empty<int>(),
                (eng, output) =>
                {
                    if (state.TargetIndices is { } liveIdx)
                        ValidateHostTargetIndices(liveIdx, state.Rows, state.Cols);
                    var denseArg = inputs.Length > 2 ? inputs[2] : null;
                    double loss = FullDistillationForwardDouble(inputs[0], inputs[1], denseArg, state.TargetIndices, state);
                    if (output.IsContiguous && output._gpuBuffer is null && !output.HasPendingGpuData)
                    {
                        var dst = output.AsWritableSpan();
                        if (!dst.IsEmpty) dst[0] = loss;
                        output.IncrementVersion();
                    }
                    else
                    {
                        DirectGpuTensorEngine.CopyResultInto(eng, new Tensor<double>(new[] { loss }, Array.Empty<int>()), output);
                    }
                },
                FullDistillationBackwardDouble,
                new object[] { state });
        }

        var sContig = studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous();
        var tContig = teacherLogits.IsContiguous ? teacherLogits : teacherLogits.Contiguous();
        var dContig = trueTargets is null ? null : (trueTargets.IsContiguous ? trueTargets : trueTargets.Contiguous());

        if (DifferentiableOps.IsRecording<double>() && trueTargetIndices is not null)
        {
            state = new FullDistillationDoubleState(
                rows, cols, temperature, alpha, hasDense,
                new Tensor<int>(trueTargetIndices.ToArray(), (int[])trueTargetIndices._shape.Clone()));
        }

        double lossVal = FullDistillationForwardDouble(sContig, tContig, dContig, state.TargetIndices, state);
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
        FullDistillationDoubleState state)
    {
        var zs = studentLogits.GetDataArray();
        var zt = teacherLogits.GetDataArray();
        double[]? dense = trueTargets?.GetDataArray();
        int[]? idxArr = null;
        if (targetIndices is not null)
        {
            var contigIdx = targetIndices.IsContiguous ? targetIndices : targetIndices.Contiguous();
            idxArr = contigIdx.GetDataArray();
        }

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
            int off = r * cols;
            double maxS = double.NegativeInfinity;
            double maxT = double.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                double sv = zs[off + c];
                double tv = zt[off + c];
                if (double.IsNaN(sv)) maxS = double.NaN;
                else if (sv > maxS) maxS = sv;
                if (double.IsNaN(tv)) maxT = double.NaN;
                else if (tv > maxT) maxT = tv;
            }

            double maxST = maxS * invTemp;
            double maxTT = maxT * invTemp;
            double sumST = 0.0;
            double sumTT = 0.0;
            double sumS1 = 0.0;
            for (int c = 0; c < cols; c++)
            {
                sumST += Math.Exp(zs[off + c] * invTemp - maxST);
                sumTT += Math.Exp(zt[off + c] * invTemp - maxTT);
                if (hasLabels)
                    sumS1 += Math.Exp(zs[off + c] - maxS);
            }

            double lseST = maxST + Math.Log(sumST);
            double lseTT = maxTT + Math.Log(sumTT);
            double lseS1 = hasLabels ? maxS + Math.Log(sumS1) : 0.0;

            double klRow = 0.0;
            double hardRow = 0.0;
            for (int c = 0; c < cols; c++)
            {
                double u = zt[off + c] * invTemp - lseTT;
                double pT = Math.Exp(u);
                if (pT > 0.0)
                {
                    double v = zs[off + c] * invTemp - lseST;
                    klRow += pT * (u - v);
                }
                if (hasLabels && dense is not null)
                {
                    double yv = dense[off + c];
                    if (yv != 0.0)
                        hardRow -= yv * (zs[off + c] - lseS1);
                }
            }

            if (hasLabels && idxArr is not null)
            {
                int y = idxArr[r];
                if (y >= 0 && y < cols)
                    hardRow = -(zs[off + y] - lseS1);
            }

            int stBase = r * 4;
            stats[stBase] = lseST;
            stats[stBase + 1] = lseTT;
            stats[stBase + 2] = lseS1;
            stats[stBase + 3] = softWeight * (klRow * tempSq) + alpha * hardRow;
        }, deterministicSafe: true);

        double total = 0.0;
        for (int r = 0; r < rows; r++)
            total += stats[r * 4 + 3];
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
        var student = inputs[0];
        var teacher = inputs[1];
        var denseTargets = inputs.Length > 2 ? inputs[2] : null;

        if (BackwardFunctions<double>.CreatesGraph
            && FullDistillationBackwardCreateGraph(gradOutput, inputs, engine, grads, student, teacher, denseTargets,
                state.TargetIndices, state.Temperature, state.Alpha))
        {
            return;
        }

        bool needStudent = DifferentiableOps.IsGradientRequired(student);
        bool needTeacher = DifferentiableOps.IsGradientRequired(teacher);
        bool needTargets = denseTargets is not null && state.Alpha > 0.0 && DifferentiableOps.IsGradientRequired(denseTargets);
        if (!needStudent && !needTeacher && !needTargets)
            return;

        var sContig = student.IsContiguous ? student : student.Contiguous();
        var tContig = teacher.IsContiguous ? teacher : teacher.Contiguous();
        var dContig = denseTargets is null ? null : (denseTargets.IsContiguous ? denseTargets : denseTargets.Contiguous());
        var gContig = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();

        int rows = state.Rows;
        int cols = state.Cols;
        double upstream = gContig.AsSpan()[0] / rows;
        double temp = state.Temperature;
        double invTemp = 1.0 / temp;
        bool hasLabels = (dContig is not null || state.TargetIndices is not null) && state.Alpha > 0.0;
        double alpha = hasLabels ? state.Alpha : 0.0;
        double softWeight = hasLabels ? (1.0 - state.Alpha) : 1.0;

        var zs = sContig.GetDataArray();
        var zt = tContig.GetDataArray();
        double[]? dense = dContig?.GetDataArray();
        int[]? idxArr = null;
        if (state.TargetIndices is { } tIdx)
        {
            var contigIdx = tIdx.IsContiguous ? tIdx : tIdx.Contiguous();
            idxArr = contigIdx.GetDataArray();
        }

        double[]? dsArr = needStudent ? new double[rows * cols] : null;
        double[]? dtArr = needTeacher ? new double[rows * cols] : null;
        double[]? dyArr = needTargets ? new double[rows * cols] : null;
        var stats = state.RowStats;

        CpuParallelSettings.ParallelForOrSerial(0, rows, 6L * rows * cols, r =>
        {
            int off = r * cols;
            int stBase = r * 4;
            double lseST = stats[stBase];
            double lseTT = stats[stBase + 1];
            double lseS1 = stats[stBase + 2];

            double rowTargetSum = 0.0;
            if (hasLabels && dense is not null && dsArr is not null)
            {
                for (int c = 0; c < cols; c++)
                    rowTargetSum += dense[off + c];
            }

            double rowKl = 0.0;
            if (dtArr is not null)
            {
                for (int c = 0; c < cols; c++)
                {
                    double u = zt[off + c] * invTemp - lseTT;
                    double pT = Math.Exp(u);
                    if (pT > 0.0)
                    {
                        double v = zs[off + c] * invTemp - lseST;
                        rowKl += pT * (u - v);
                    }
                }
            }

            int validIdx = -1;
            if (hasLabels && idxArr is not null)
            {
                int y = idxArr[r];
                if (y >= 0 && y < cols) validIdx = y;
            }

            double softScale = upstream * softWeight * temp;
            double hardScale = upstream * alpha;

            for (int c = 0; c < cols; c++)
            {
                double u = zt[off + c] * invTemp - lseTT;
                double v = zs[off + c] * invTemp - lseST;
                double pTT = Math.Exp(u);

                if (dsArr is not null)
                {
                    double pST = Math.Exp(v);
                    double gradVal = softScale * (pST - pTT);
                    if (hasLabels)
                    {
                        if (dense is not null)
                            gradVal += hardScale * (rowTargetSum * Math.Exp(zs[off + c] - lseS1) - dense[off + c]);
                        else if (validIdx >= 0)
                            gradVal += hardScale * (Math.Exp(zs[off + c] - lseS1) - ((c == validIdx) ? 1.0 : 0.0));
                    }
                    dsArr[off + c] = gradVal;
                }

                if (dtArr is not null)
                    dtArr[off + c] = softScale * pTT * ((u - v) - rowKl);

                if (dyArr is not null)
                    dyArr[off + c] = -hardScale * (zs[off + c] - lseS1);
            }
        }, deterministicSafe: true);

        if (dsArr is not null)
            DifferentiableOps.AccumulateGrad(grads, student, new Tensor<double>(dsArr, (int[])student._shape.Clone()), engine);
        if (dtArr is not null)
            DifferentiableOps.AccumulateGrad(grads, teacher, new Tensor<double>(dtArr, (int[])teacher._shape.Clone()), engine);
        if (dyArr is not null && denseTargets is not null)
            DifferentiableOps.AccumulateGrad(grads, denseTargets, new Tensor<double>(dyArr, (int[])denseTargets._shape.Clone()), engine);
    }

    internal sealed class SparseDistillationDoubleState
    {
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
            RowStats = new double[rows * 6];
        }

        public int Rows { get; }
        public int Cols { get; }
        public int K { get; }
        public double Temperature { get; }
        public double Alpha { get; }
        public bool HasDenseTargets { get; }
        public Tensor<int> TopIndices { get; }
        public Tensor<int>? TargetIndices { get; }
        public double[] RowStats { get; }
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
        double alpha)
    {
        bool hasDense = trueTargets is not null;
        var state = new SparseDistillationDoubleState(rows, cols, k, temperature, alpha, hasDense, teacherTopIndices, trueTargetIndices);

        if (GraphMode.IsActive)
        {
            if (GraphMode.Current is not { } scope || !scope.BindEngine(this))
            {
                return SparseTopKTailDistillationLossDecomposed(
                    this, studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha);
            }

            var inputs = hasDense && trueTargets is not null
                ? new[]
                {
                    studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous(),
                    teacherTopProbs.IsContiguous ? teacherTopProbs : teacherTopProbs.Contiguous(),
                    trueTargets.IsContiguous ? trueTargets : trueTargets.Contiguous()
                }
                : new[]
                {
                    studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous(),
                    teacherTopProbs.IsContiguous ? teacherTopProbs : teacherTopProbs.Contiguous()
                };

            return scope.RecordVariadic(
                LazyNodeType.Custom,
                "SparseTopKTailDistillationLoss",
                inputs,
                Array.Empty<int>(),
                (eng, output) =>
                {
                    ValidateHostSparseTopIndices(state.TopIndices, state.Rows, state.Cols, state.K);
                    if (state.TargetIndices is { } liveIdx)
                        ValidateHostTargetIndices(liveIdx, state.Rows, state.Cols);
                    var denseArg = inputs.Length > 2 ? inputs[2] : null;
                    double loss = SparseDistillationForwardDouble(inputs[0], inputs[1], state.TopIndices, denseArg, state.TargetIndices, state);
                    if (output.IsContiguous && output._gpuBuffer is null && !output.HasPendingGpuData)
                    {
                        var dst = output.AsWritableSpan();
                        if (!dst.IsEmpty) dst[0] = loss;
                        output.IncrementVersion();
                    }
                    else
                    {
                        DirectGpuTensorEngine.CopyResultInto(eng, new Tensor<double>(new[] { loss }, Array.Empty<int>()), output);
                    }
                },
                SparseDistillationBackwardDouble,
                new object[] { state });
        }

        var sContig = studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous();
        var qContig = teacherTopProbs.IsContiguous ? teacherTopProbs : teacherTopProbs.Contiguous();
        var dContig = trueTargets is null ? null : (trueTargets.IsContiguous ? trueTargets : trueTargets.Contiguous());

        if (DifferentiableOps.IsRecording<double>())
        {
            var snapTop = new Tensor<int>(teacherTopIndices.ToArray(), (int[])teacherTopIndices._shape.Clone());
            var snapTgt = trueTargetIndices is null ? null : new Tensor<int>(trueTargetIndices.ToArray(), (int[])trueTargetIndices._shape.Clone());
            state = new SparseDistillationDoubleState(rows, cols, k, temperature, alpha, hasDense, snapTop, snapTgt);
        }

        double lossVal = SparseDistillationForwardDouble(sContig, qContig, state.TopIndices, dContig, state.TargetIndices, state);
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
        SparseDistillationDoubleState state)
    {
        var zs = studentLogits.GetDataArray();
        var qTop = teacherTopProbs.GetDataArray();
        var topIdxContig = teacherTopIndices.IsContiguous ? teacherTopIndices : teacherTopIndices.Contiguous();
        var topIdx = topIdxContig.GetDataArray();
        double[]? dense = trueTargets?.GetDataArray();
        int[]? tgtIdx = null;
        if (targetIndices is not null)
        {
            var contigTgt = targetIndices.IsContiguous ? targetIndices : targetIndices.Contiguous();
            tgtIdx = contigTgt.GetDataArray();
        }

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
            int so = r * cols;
            int ko = r * k;

            double maxS = double.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                double sv = zs[so + c];
                if (double.IsNaN(sv)) maxS = double.NaN;
                else if (sv > maxS) maxS = sv;
            }

            double maxST = maxS * invTemp;
            double sumST = 0.0;
            double sumS1 = 0.0;
            for (int c = 0; c < cols; c++)
            {
                sumST += Math.Exp(zs[so + c] * invTemp - maxST);
                if (hasLabels)
                    sumS1 += Math.Exp(zs[so + c] - maxS);
            }

            double lseST = maxST + Math.Log(sumST);
            double lseS1 = hasLabels ? maxS + Math.Log(sumS1) : 0.0;

            double mTeacher = 0.0;
            double sTop = 0.0;
            double sumTopKl = 0.0;
            for (int j = 0; j < k; j++)
            {
                int idx = topIdx[ko + j];
                double q = qTop[ko + j];
                double stuLog = zs[so + idx] * invTemp - lseST;
                mTeacher += q;
                sTop += Math.Exp(stuLog);
                if (q > 0.0)
                    sumTopKl += q * (Math.Log(q) - stuLog);
            }

            double qTail = 0.0;
            double logSTail = double.NegativeInfinity;
            double rowKl = sumTopKl;

            if (k < cols)
            {
                qTail = Math.Max(0.0, 1.0 - mTeacher);
                double fastTail = 1.0 - sTop;
                if (fastTail > SparseTailFastThresholdDouble)
                {
                    logSTail = Math.Log(fastTail);
                }
                else
                {
                    logSTail = ComputeExactTailLseDouble(zs, so, cols, topIdx, ko, k, invTemp, lseST);
                }

                if (qTail > 0.0)
                    rowKl += qTail * (Math.Log(qTail) - logSTail);
            }

            double hardRow = 0.0;
            if (hasLabels)
            {
                if (dense is not null)
                {
                    for (int c = 0; c < cols; c++)
                    {
                        double tv = dense[so + c];
                        if (tv != 0.0)
                            hardRow -= tv * (zs[so + c] - lseS1);
                    }
                }
                else if (tgtIdx is not null)
                {
                    int y = tgtIdx[r];
                    if (y >= 0 && y < cols)
                        hardRow = -(zs[so + y] - lseS1);
                }
            }

            int stBase = r * 6;
            stats[stBase] = lseST;
            stats[stBase + 1] = lseS1;
            stats[stBase + 2] = mTeacher;
            stats[stBase + 3] = qTail;
            stats[stBase + 4] = logSTail;
            stats[stBase + 5] = softWeight * (rowKl * tempSq) + alpha * hardRow;
        }, deterministicSafe: true);

        double total = 0.0;
        for (int r = 0; r < rows; r++)
            total += stats[r * 6 + 5];
        return total / rows;
    }

    private static double ComputeExactTailLseDouble(
        double[] zs, int so, int cols, int[] topIdx, int io, int k, double invTemp, double lseST)
    {
        byte[] rentedMask = ArrayPool<byte>.Shared.Rent(cols);
        try
        {
            Array.Clear(rentedMask, 0, cols);
            for (int j = 0; j < k; j++)
                rentedMask[topIdx[io + j]] = 1;

            double maxTailLog = double.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                if (rentedMask[c] != 0) continue;
                double l = zs[so + c] * invTemp - lseST;
                if (double.IsNaN(l)) return double.NaN;
                if (l > maxTailLog) maxTailLog = l;
            }

            if (double.IsNegativeInfinity(maxTailLog))
                return double.NegativeInfinity;

            double sumTailExp = 0.0;
            for (int c = 0; c < cols; c++)
            {
                if (rentedMask[c] != 0) continue;
                double l = zs[so + c] * invTemp - lseST;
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
        var student = inputs[0];
        var topProbs = inputs[1];
        var denseTargets = inputs.Length > 2 ? inputs[2] : null;

        if (BackwardFunctions<double>.CreatesGraph
            && SparseDistillationBackwardCreateGraph(gradOutput, inputs, engine, grads, student, topProbs, state.TopIndices,
                denseTargets, state.TargetIndices, state.Temperature, state.Alpha))
        {
            return;
        }

        bool needStudent = DifferentiableOps.IsGradientRequired(student);
        bool needTopProbs = DifferentiableOps.IsGradientRequired(topProbs);
        bool needTargets = denseTargets is not null && state.Alpha > 0.0 && DifferentiableOps.IsGradientRequired(denseTargets);
        if (!needStudent && !needTopProbs && !needTargets)
            return;

        var sContig = student.IsContiguous ? student : student.Contiguous();
        var qContig = topProbs.IsContiguous ? topProbs : topProbs.Contiguous();
        var dContig = denseTargets is null ? null : (denseTargets.IsContiguous ? denseTargets : denseTargets.Contiguous());
        var gContig = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
        var topIdxContig = state.TopIndices.IsContiguous ? state.TopIndices : state.TopIndices.Contiguous();
        var topIdx = topIdxContig.GetDataArray();

        int rows = state.Rows;
        int cols = state.Cols;
        int k = state.K;
        double upstream = gContig.AsSpan()[0] / rows;
        double temp = state.Temperature;
        double invTemp = 1.0 / temp;
        double tempSq = temp * temp;
        bool hasLabels = (dContig is not null || state.TargetIndices is not null) && state.Alpha > 0.0;
        double alpha = hasLabels ? state.Alpha : 0.0;
        double softWeight = hasLabels ? (1.0 - state.Alpha) : 1.0;

        var zs = sContig.GetDataArray();
        var qTop = qContig.GetDataArray();
        double[]? dense = dContig?.GetDataArray();
        int[]? tgtIdx = null;
        if (state.TargetIndices is { } tIdx)
        {
            var contigTgt = tIdx.IsContiguous ? tIdx : tIdx.Contiguous();
            tgtIdx = contigTgt.GetDataArray();
        }

        double[]? dsArr = needStudent ? new double[rows * cols] : null;
        double[]? dqArr = needTopProbs ? new double[rows * k] : null;
        double[]? dyArr = needTargets ? new double[rows * cols] : null;
        var stats = state.RowStats;

        CpuParallelSettings.ParallelForOrSerial(0, rows, 4L * rows * (cols + k), r =>
        {
            int so = r * cols;
            int ko = r * k;
            int stBase = r * 6;
            double lseST = stats[stBase];
            double lseS1 = stats[stBase + 1];
            double mTeacher = stats[stBase + 2];
            double qTail = stats[stBase + 3];
            double logSTail = stats[stBase + 4];
            double totalMass = k == cols ? mTeacher : mTeacher + qTail;
            double softScale = upstream * softWeight * temp;
            double hardScale = upstream * alpha;

            int validIdx = -1;
            if (hasLabels && tgtIdx is not null)
            {
                int y = tgtIdx[r];
                if (y >= 0 && y < cols) validIdx = y;
            }

            double rowTargetSum = 0.0;
            if (hasLabels && dense is not null && dsArr is not null)
            {
                for (int c = 0; c < cols; c++)
                    rowTargetSum += dense[so + c];
            }

            if (dsArr is not null)
            {
                bool activeTail = k < cols && qTail > 0.0 && !double.IsNegativeInfinity(logSTail);
                for (int c = 0; c < cols; c++)
                {
                    double l = zs[so + c] * invTemp - lseST;
                    double pST = Math.Exp(l);
                    double tailTarget = activeTail ? qTail * Math.Exp(Math.Min(l - logSTail, 2.0)) : 0.0;
                    double gradVal = softScale * (totalMass * pST - tailTarget);
                    if (hasLabels)
                    {
                        double pS1 = Math.Exp(zs[so + c] - lseS1);
                        if (dense is not null)
                            gradVal += hardScale * (rowTargetSum * pS1 - dense[so + c]);
                        else if (validIdx >= 0)
                            gradVal += hardScale * (pS1 - ((c == validIdx) ? 1.0 : 0.0));
                    }
                    dsArr[so + c] = gradVal;
                }

                for (int j = 0; j < k; j++)
                {
                    int c = topIdx[ko + j];
                    double pST = Math.Exp(zs[so + c] * invTemp - lseST);
                    double gradVal = softScale * (totalMass * pST - qTop[ko + j]);
                    if (hasLabels)
                    {
                        double pS1 = Math.Exp(zs[so + c] - lseS1);
                        if (dense is not null)
                            gradVal += hardScale * (rowTargetSum * pS1 - dense[so + c]);
                        else if (validIdx >= 0)
                            gradVal += hardScale * (pS1 - ((c == validIdx) ? 1.0 : 0.0));
                    }
                    dsArr[so + c] = gradVal;
                }
            }

            if (dqArr is not null)
            {
                double qScale = upstream * softWeight * tempSq;
                bool hasActiveTailDerivative = k < cols && mTeacher < 1.0 && qTail > 0.0;
                double tailTerm = hasActiveTailDerivative ? (Math.Log(qTail) + 1.0 - logSTail) : 0.0;
                for (int j = 0; j < k; j++)
                {
                    int c = topIdx[ko + j];
                    double q = qTop[ko + j];
                    double stuLog = zs[so + c] * invTemp - lseST;
                    double dTop = q > 0.0 ? (Math.Log(q) + 1.0 - stuLog) : 0.0;
                    dqArr[ko + j] = qScale * (dTop - tailTerm);
                }
            }

            if (dyArr is not null)
            {
                for (int c = 0; c < cols; c++)
                    dyArr[so + c] = -hardScale * (zs[so + c] - lseS1);
            }
        }, deterministicSafe: true);

        if (dsArr is not null)
            DifferentiableOps.AccumulateGrad(grads, student, new Tensor<double>(dsArr, (int[])student._shape.Clone()), engine);
        if (dqArr is not null)
            DifferentiableOps.AccumulateGrad(grads, topProbs, new Tensor<double>(dqArr, (int[])topProbs._shape.Clone()), engine);
        if (dyArr is not null && denseTargets is not null)
            DifferentiableOps.AccumulateGrad(grads, denseTargets, new Tensor<double>(dyArr, (int[])denseTargets._shape.Clone()), engine);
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

            var topIndices = new Tensor<int>((int[])outShape.Clone());
            var inputContig = logits.IsContiguous ? logits : logits.Contiguous();
            var topProbs = scope.RecordVariadic(
                LazyNodeType.Custom,
                "TemperatureSoftmaxTopK",
                new[] { inputContig },
                outShape,
                (eng, output) =>
                {
                    var probsOut = new double[rows * k];
                    var idxOut = new int[rows * k];
                    var src = inputContig.IsContiguous ? inputContig : inputContig.Contiguous();
                    TemperatureSoftmaxTopKCoreDouble(src, rows, cols, k, temperature, probsOut, idxOut);
                    idxOut.AsSpan().CopyTo(topIndices.AsWritableSpan());
                    topIndices.IncrementVersion();
                    if (output.IsContiguous && output._gpuBuffer is null && !output.HasPendingGpuData)
                    {
                        probsOut.AsSpan().CopyTo(output.AsWritableSpan());
                        output.IncrementVersion();
                    }
                    else
                    {
                        DirectGpuTensorEngine.CopyResultInto(eng, new Tensor<double>(probsOut, (int[])outShape.Clone()), output);
                    }
                },
                null,
                new object[] { temperature, k });
            return (topProbs, topIndices);
        }

        var zContig = logits.IsContiguous ? logits : logits.Contiguous();
        var probsData = new double[rows * k];
        var indicesData = new int[rows * k];
        TemperatureSoftmaxTopKCoreDouble(zContig, rows, cols, k, temperature, probsData, indicesData);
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
        var z = logits.GetDataArray();
        double invTemp = 1.0 / temperature;

        CpuParallelSettings.ParallelForOrSerial(0, rows, 4L * rows * (cols + k), r =>
        {
            int zo = r * cols;
            double maxZ = double.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                double v = z[zo + c];
                if (double.IsNaN(v)) maxZ = double.NaN;
                else if (v > maxZ) maxZ = v;
            }
            double maxZT = maxZ * invTemp;
            double sumExp = 0.0;
            for (int c = 0; c < cols; c++)
                sumExp += Math.Exp(z[zo + c] * invTemp - maxZT);
            double lse = maxZT + Math.Log(sumExp);

            int outBase = r * k;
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
                    topProbs[outBase + end] = double.IsNaN(wv) ? wv : Math.Exp(wv * invTemp - lse);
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
        }, deterministicSafe: true);
    }

    private static bool TopKBeforeDouble(double va, int ia, double vb, int ib)
    {
        bool na = double.IsNaN(va);
        bool nb = double.IsNaN(vb);
        if (na != nb) return na;
        if (!na && va != vb) return va > vb;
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
