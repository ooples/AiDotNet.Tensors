// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    private sealed class FullDistillationRecordedNode
    {
        public FullDistillationRecordedNode(int rows, int cols, double temperature, double alpha, Tensor<int>? targetIndices)
        {
            Rows = rows;
            Cols = cols;
            Temperature = temperature;
            Alpha = alpha;
            TargetIndices = targetIndices;
        }

        public int Rows { get; }
        public int Cols { get; }
        public double Temperature { get; }
        public double Alpha { get; }
        public Tensor<int>? TargetIndices { get; }
        public Tensor<float>? RowStats { get; set; }
    }

    private sealed class SparseDistillationRecordedNode
    {
        public SparseDistillationRecordedNode(
            int rows,
            int cols,
            int k,
            double temperature,
            double alpha,
            Tensor<int> topIndices,
            Tensor<int>? targetIndices)
        {
            Rows = rows;
            Cols = cols;
            K = k;
            Temperature = temperature;
            Alpha = alpha;
            TopIndices = topIndices;
            TargetIndices = targetIndices;
        }

        public int Rows { get; }
        public int Cols { get; }
        public int K { get; }
        public double Temperature { get; }
        public double Alpha { get; }
        public Tensor<int> TopIndices { get; }
        public Tensor<int>? TargetIndices { get; }
        public Tensor<float>? RowStats { get; set; }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorDistillationKlCrossEntropy<T>(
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

        if (TryRecordFullDistillationGpu(studentLogits, teacherLogits, trueTargets, trueTargetIndices, rows, cols, temperature, alpha) is { } recorded)
            return recorded;

        if (TryExecuteFullDistillationEagerGpu(studentLogits, teacherLogits, trueTargets, trueTargetIndices, rows, cols, temperature, alpha) is { } eager)
            return eager;

        return base.TensorDistillationKlCrossEntropy(studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha);
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorSparseTopKTailDistillationLoss<T>(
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

        if (TryRecordSparseDistillationGpu(studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, rows, cols, k, temperature, alpha) is { } recorded)
            return recorded;

        if (TryExecuteSparseDistillationEagerGpu(studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, rows, cols, k, temperature, alpha) is { } eager)
            return eager;

        if (typeof(T) == typeof(float) && TryGetBackend(out _))
        {
            // Keep large-K (k > 256) sparse distillation executing on the GPU via composed device ops.
            return CpuEngine.SparseTopKTailDistillationLossDecomposed(
                this, studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha);
        }

        return base.TensorSparseTopKTailDistillationLoss(
            studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha);
    }

    /// <inheritdoc/>
    public override (Tensor<T> TopProbs, Tensor<int> TopIndices) TensorTemperatureSoftmaxTopK<T>(
        Tensor<T> logits,
        double temperature,
        int k)
    {
        ValidateTemperatureSoftmaxTopK(logits, temperature, k, out int rows, out int cols, out int[] outShape);

        if (!GraphMode.IsActive && DifferentiableOps.IsRecording<T>())
            return CpuEngine.TemperatureSoftmaxTopKDecomposed(this, logits, temperature, k);

        if (TryRecordTemperatureSoftmaxTopKGpu(logits, rows, cols, k, temperature, outShape, out var recProbs, out var recIndices)
            && recProbs is not null && recIndices is not null)
        {
            return (recProbs, recIndices);
        }

        if (TryExecuteTemperatureSoftmaxTopKEagerGpu(logits, rows, cols, k, temperature, outShape, out var eagerProbs, out var eagerIndices)
            && eagerProbs is not null && eagerIndices is not null)
        {
            return (eagerProbs, eagerIndices);
        }

        if (typeof(T) == typeof(float) && TryGetBackend(out _))
            return CpuEngine.TemperatureSoftmaxTopKDecomposed(this, logits, temperature, k);

        return base.TensorTemperatureSoftmaxTopK(logits, temperature, k);
    }

    // =====================================================================
    // Full-Vocabulary Knowledge Distillation (GraphMode + Eager GPU)
    // =====================================================================

    private Tensor<T>? TryRecordFullDistillationGpu<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols,
        double temperature,
        double alpha)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float)
            || Gpu.AutocastScope.IsEnabled
            || GraphMode.Current is not { } scope
            || PlacementBackend is not IKnowledgeDistillationBackend
            || !studentLogits.IsContiguous
            || !teacherLogits.IsContiguous
            || (trueTargets is not null && !trueTargets.IsContiguous)
            || (trueTargetIndices is not null && !trueTargetIndices.IsContiguous)
            || !scope.BindEngine(this))
        {
            return null;
        }

        if (trueTargetIndices is not null && HasResidentIndexStorage(trueTargetIndices) && TryGetBackend(out var prepBackend))
            PrepareResidentIndexForCompiledStep(prepBackend, trueTargetIndices);

        var node = new FullDistillationRecordedNode(rows, cols, temperature, alpha, trueTargetIndices);
        var recordedInputs = trueTargets is not null
            ? new[] { studentLogits, teacherLogits, trueTargets }
            : new[] { studentLogits, teacherLogits };

        return scope.RecordVariadic(
            LazyNodeType.Custom,
            "DistillationKlCrossEntropy",
            recordedInputs,
            Array.Empty<int>(),
            (eng, output) =>
            {
                var gpu = eng.Cast<DirectGpuTensorEngine>();
                using var __op = gpu.EnterGpuOp();
                var backend = gpu.GetBackend() ?? throw new InvalidOperationException("No GPU backend.");
                var kd = (IKnowledgeDistillationBackend)backend;
                node.RowStats ??= Tensor<float>.FromGpuBuffer(
                    backend,
                    backend.AllocateBuffer(KnowledgeDistillationKernelLimits.FullRowStatsStride * rows),
                    new[] { KnowledgeDistillationKernelLimits.FullRowStatsStride * rows },
                    Gpu.GpuTensorRole.Intermediate,
                    ownsBuffer: true);
                var stats = node.RowStats._gpuBuffer ?? throw new InvalidOperationException("The distillation loss node lost its row statistics.");

                using var sBuf = gpu.GetOrAllocateBuffer(backend, recordedInputs[0]);
                using var tBuf = gpu.GetOrAllocateBuffer(backend, recordedInputs[1]);
                OwnedBuffer denseOwned = default;
                OwnedBuffer idxOwned = default;
                IGpuBuffer? denseBuf = null;
                IGpuBuffer? idxBuf = null;
                bool hasLabels = alpha > 0.0 && (recordedInputs.Length > 2 || node.TargetIndices is not null);
                try
                {
                    if (hasLabels)
                    {
                        if (recordedInputs.Length > 2)
                        {
                            denseOwned = gpu.GetOrAllocateBuffer(backend, recordedInputs[2]);
                            denseBuf = denseOwned.Buffer;
                        }
                        else if (node.TargetIndices is { } tgtIdx)
                        {
                            idxOwned = gpu.GetOrAllocateInt32IndexBuffer(backend, tgtIdx, originalIndices: tgtIdx);
                            idxBuf = idxOwned.Buffer;
                        }
                    }

                    var loss = AllocateFullyWrittenOutputBuffer(backend, 1);
                    bool ownsLoss = true;
                    try
                    {
                        if (!kd.TryDistillationLossForward(
                                sBuf.Buffer, tBuf.Buffer, denseBuf, idxBuf, stats, loss.Buffer,
                                rows, cols, (float)temperature, hasLabels ? (float)alpha : 0f))
                        {
                            throw new NotSupportedException("The GPU backend declined fused full-vocabulary distillation forward.");
                        }

                        var tensor = gpu.DeferTensorResult<T>(backend, loss.Buffer, 1, Array.Empty<int>());
                        loss.RelinquishOwnership();
                        ownsLoss = false;
                        CopyResultInto(eng, tensor, output);
                    }
                    finally
                    {
                        if (ownsLoss) loss.Dispose();
                    }
                }
                finally
                {
                    denseOwned.Dispose();
                    idxOwned.Dispose();
                }
            },
            (gradOutput, inputs, _, _, engine, grads) =>
            {
                ExecuteFullDistillationGpuBackward(gradOutput, inputs, engine, grads, node);
            },
            new object[] { node });
    }

    private Tensor<T>? TryExecuteFullDistillationEagerGpu<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols,
        double temperature,
        double alpha)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float)
            || Gpu.AutocastScope.IsEnabled
            || GraphMode.IsActive
            || !TryGetBackend(out var backend)
            || backend is not IKnowledgeDistillationBackend kd)
        {
            return null;
        }

        var sContig = studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous();
        var tContig = teacherLogits.IsContiguous ? teacherLogits : teacherLogits.Contiguous();
        var dContig = trueTargets is null ? null : (trueTargets.IsContiguous ? trueTargets : trueTargets.Contiguous());
        var iContig = trueTargetIndices is null ? null : (Tensor<int>)(trueTargetIndices.IsContiguous ? trueTargetIndices : trueTargetIndices.Contiguous());
        bool hasLabels = alpha > 0.0 && (dContig is not null || iContig is not null);
        bool recording = DifferentiableOps.IsRecording<T>();

        OwnedBuffer denseOwned = default;
        OwnedBuffer idxOwned = default;
        OwnedBuffer scratchStats = default;
        Tensor<float>? savedStatsTensor = null;
        var lossBuf = default(OwnedBuffer);
        bool ownsLoss = false;

        try
        {
            using var sBuf = GetOrAllocateBuffer(backend, sContig);
            using var tBuf = GetOrAllocateBuffer(backend, tContig);
            IGpuBuffer? denseBuf = null;
            IGpuBuffer? idxBuf = null;

            if (hasLabels)
            {
                if (dContig is not null)
                {
                    denseOwned = GetOrAllocateBuffer(backend, dContig);
                    denseBuf = denseOwned.Buffer;
                }
                else if (iContig is not null)
                {
                    idxOwned = GetOrAllocateInt32IndexBuffer(backend, iContig, originalIndices: trueTargetIndices);
                    idxBuf = idxOwned.Buffer;
                }
            }

            int statsLen = KnowledgeDistillationKernelLimits.FullRowStatsStride * rows;
            IGpuBuffer statsBuffer;
            if (recording)
            {
                savedStatsTensor = Tensor<float>.FromGpuBuffer(
                    backend,
                    backend.AllocateBuffer(statsLen),
                    new[] { statsLen },
                    Gpu.GpuTensorRole.Intermediate,
                    ownsBuffer: true);
                statsBuffer = savedStatsTensor._gpuBuffer ?? throw new InvalidOperationException("Failed to allocate rowStats.");
            }
            else
            {
                scratchStats = AllocateFullyWrittenOutputBuffer(backend, statsLen);
                statsBuffer = scratchStats.Buffer;
            }

            lossBuf = AllocateFullyWrittenOutputBuffer(backend, 1);
            ownsLoss = true;

            if (!kd.TryDistillationLossForward(
                    sBuf.Buffer, tBuf.Buffer, denseBuf, idxBuf, statsBuffer, lossBuf.Buffer,
                    rows, cols, (float)temperature, hasLabels ? (float)alpha : 0f))
            {
                lossBuf.Dispose();
                ownsLoss = false;
                savedStatsTensor?.Dispose();
                return null;
            }

            var result = DeferTensorResult<T>(backend, lossBuf.Buffer, 1, Array.Empty<int>());
            lossBuf.RelinquishOwnership();
            ownsLoss = false;

            if (recording)
            {
                var snapIndices = iContig is not null && hasLabels ? SnapshotIndices(backend, iContig) : null;
                var eagerNode = new FullDistillationRecordedNode(rows, cols, temperature, alpha, snapIndices)
                {
                    RowStats = savedStatsTensor
                };
                var tapeInputs = trueTargets is not null
                    ? new[] { studentLogits, teacherLogits, trueTargets }
                    : new[] { studentLogits, teacherLogits };
                DifferentiableOps.RecordIfActive(
                    "DistillationKlCrossEntropy",
                    result,
                    tapeInputs,
                    (gradOut, ins, _, _, eng, grads) => ExecuteFullDistillationGpuBackward(gradOut, ins, eng, grads, eagerNode),
                    new object[] { eagerNode });
            }

            return result;
        }
        catch
        {
            if (ownsLoss) lossBuf.Dispose();
            savedStatsTensor?.Dispose();
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
        finally
        {
            scratchStats.Dispose();
            denseOwned.Dispose();
            idxOwned.Dispose();
        }
    }

    private static void ExecuteFullDistillationGpuBackward<T>(
        Tensor<T> gradOutput,
        Tensor<T>[] inputs,
        IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads,
        FullDistillationRecordedNode node)
    {
        var student = inputs[0];
        var teacher = inputs[1];
        var denseTargets = inputs.Length > 2 ? inputs[2] : null;

        if (BackwardFunctions<T>.TryCompositeBackward(
                gradOutput,
                inputs,
                engine,
                grads,
                e => CpuEngine.DistillationKlCrossEntropyDecomposed(
                    e, student, teacher, denseTargets, node.TargetIndices, node.Temperature, node.Alpha)))
        {
            return;
        }

        bool needStudent = DifferentiableOps.IsGradientRequired(student);
        bool needTeacher = DifferentiableOps.IsGradientRequired(teacher);
        bool hasLabels = node.Alpha > 0.0 && (denseTargets is not null || node.TargetIndices is not null);
        bool needTargets = hasLabels && denseTargets is not null && DifferentiableOps.IsGradientRequired(denseTargets);
        if (!needStudent && !needTeacher && !needTargets)
            return;

        int rows = node.Rows;
        int cols = node.Cols;
        int classAxis = student.Rank - 1;
        var numOps = Helpers.MathHelper.GetNumericOperations<T>();

        // Secondary gradients (when teacherLogits or soft trueTargets are themselves trainable) use device-resident ops.
        if (needTeacher)
        {
            double softWeight = hasLabels ? (1.0 - node.Alpha) : 1.0;
            T invT = numOps.FromDouble(1.0 / node.Temperature);
            var stuLog = engine.TensorLogSoftmax(engine.TensorMultiplyScalar(student, invT), classAxis);
            var teaLog = engine.TensorLogSoftmax(engine.TensorMultiplyScalar(teacher, invT), classAxis);
            var teaSoft = engine.TensorExp(teaLog);
            var delta = engine.TensorSubtract(teaLog, stuLog);
            var rowKl = engine.ReduceSum(engine.TensorMultiply(teaSoft, delta), new[] { classAxis }, keepDims: true);
            var centered = engine.TensorSubtract(delta, engine.TensorBroadcastTo(rowKl, (int[])student._shape.Clone()));
            var scaleScalar = engine.TensorMultiplyScalar(
                engine.Reshape(gradOutput, new[] { 1 }),
                numOps.FromDouble(softWeight * node.Temperature / rows));
            var ones = Enumerable.Repeat(1, student.Rank).ToArray();
            var dTeacher = engine.TensorMultiply(
                engine.TensorMultiply(teaSoft, centered),
                engine.TensorBroadcastTo(engine.Reshape(scaleScalar, ones), (int[])teacher._shape.Clone()));
            DifferentiableOps.AccumulateGrad(grads, teacher, dTeacher, engine);
        }

        if (needTargets && denseTargets is not null)
        {
            var negHardScale = engine.TensorMultiplyScalar(
                engine.Reshape(gradOutput, new[] { 1 }),
                numOps.FromDouble(-node.Alpha / rows));
            var ones = Enumerable.Repeat(1, student.Rank).ToArray();
            var dTargets = engine.TensorMultiply(
                engine.TensorLogSoftmax(student, classAxis),
                engine.TensorBroadcastTo(engine.Reshape(negHardScale, ones), (int[])denseTargets._shape.Clone()));
            DifferentiableOps.AccumulateGrad(grads, denseTargets, dTargets, engine);
        }

        if (!needStudent)
            return;

        var gpu = engine.Cast<DirectGpuTensorEngine>();
        using var __gpuOp = gpu.EnterGpuOp();
        var backend = gpu.GetBackend() ?? throw new InvalidOperationException("No GPU backend.");
        var kd = (IKnowledgeDistillationBackend)backend;
        var stats = node.RowStats?._gpuBuffer ?? throw new InvalidOperationException("The distillation loss backward ran before forward.");

        var sContig = student.IsContiguous ? student : student.Contiguous();
        var tContig = teacher.IsContiguous ? teacher : teacher.Contiguous();
        var gContig = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();

        using var sBuf = gpu.GetOrAllocateBuffer(backend, sContig);
        using var tBuf = gpu.GetOrAllocateBuffer(backend, tContig);
        using var gBuf = gpu.GetOrAllocateBuffer(backend, gContig);

        OwnedBuffer denseOwned = default;
        OwnedBuffer idxOwned = default;
        IGpuBuffer? denseBuf = null;
        IGpuBuffer? idxBuf = null;

        try
        {
            if (hasLabels)
            {
                if (denseTargets is not null)
                {
                    var dContig = denseTargets.IsContiguous ? denseTargets : denseTargets.Contiguous();
                    denseOwned = gpu.GetOrAllocateBuffer(backend, dContig);
                    denseBuf = denseOwned.Buffer;
                }
                else if (node.TargetIndices is { } tgtIdx)
                {
                    var iContig = (Tensor<int>)(tgtIdx.IsContiguous ? tgtIdx : tgtIdx.Contiguous());
                    idxOwned = gpu.GetOrAllocateInt32IndexBuffer(backend, iContig, originalIndices: tgtIdx);
                    idxBuf = idxOwned.Buffer;
                }
            }

            var into = DifferentiableOps.PeekDirectDeviceGradTarget(grads, student, engine, out bool add);
            var target = gpu.ResolveDirectGradTarget(backend, into, student.Length, sBuf.Buffer, tBuf.Buffer, gBuf.Buffer);
            if (into is not null
                && target is not null
                && target.Handle != stats.Handle
                && (denseBuf is null || target.Handle != denseBuf.Handle)
                && (idxBuf is null || target.Handle != idxBuf.Handle))
            {
                if (!kd.TryDistillationLossBackward(
                        sBuf.Buffer, tBuf.Buffer, denseBuf, idxBuf, stats, gBuf.Buffer, target,
                        rows, cols, (float)node.Temperature, hasLabels ? (float)node.Alpha : 0f, add))
                {
                    throw new NotSupportedException("The GPU backend declined fused full-vocabulary distillation backward.");
                }
                into.IncrementVersion();
                gpu.BindResidentBuffer(into, target, backend);
                DifferentiableOps.CommitDirectGradWrite(grads, student, into);
                return;
            }

            var dz = AllocateFullyWrittenOutputBuffer(backend, student.Length);
            bool ownsDz = true;
            try
            {
                if (!kd.TryDistillationLossBackward(
                        sBuf.Buffer, tBuf.Buffer, denseBuf, idxBuf, stats, gBuf.Buffer, dz.Buffer,
                        rows, cols, (float)node.Temperature, hasLabels ? (float)node.Alpha : 0f, add: false))
                {
                    throw new NotSupportedException("The GPU backend declined fused full-vocabulary distillation backward.");
                }
                var grad = gpu.DeferTensorResult<T>(backend, dz.Buffer, student.Length, (int[])student._shape.Clone());
                dz.RelinquishOwnership();
                ownsDz = false;
                DifferentiableOps.AccumulateGrad(grads, student, grad, engine);
            }
            finally
            {
                if (ownsDz) dz.Dispose();
            }
        }
        finally
        {
            denseOwned.Dispose();
            idxOwned.Dispose();
        }
    }

    // =====================================================================
    // Sparse Top-K + Tail-Bucket Distillation (GraphMode + Eager GPU)
    // =====================================================================

    private Tensor<T>? TryRecordSparseDistillationGpu<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols,
        int k,
        double temperature,
        double alpha)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float)
            || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || Gpu.AutocastScope.IsEnabled
            || GraphMode.Current is not { } scope
            || PlacementBackend is not IKnowledgeDistillationBackend
            || !studentLogits.IsContiguous
            || !teacherTopProbs.IsContiguous
            || !teacherTopIndices.IsContiguous
            || (trueTargets is not null && !trueTargets.IsContiguous)
            || (trueTargetIndices is not null && !trueTargetIndices.IsContiguous)
            || !scope.BindEngine(this))
        {
            return null;
        }

        if (TryGetBackend(out var prepBackend))
        {
            if (HasResidentIndexStorage(teacherTopIndices))
                PrepareResidentIndexForCompiledStep(prepBackend, teacherTopIndices);
            if (trueTargetIndices is not null && HasResidentIndexStorage(trueTargetIndices))
                PrepareResidentIndexForCompiledStep(prepBackend, trueTargetIndices);
        }

        var node = new SparseDistillationRecordedNode(rows, cols, k, temperature, alpha, teacherTopIndices, trueTargetIndices);
        var recordedInputs = trueTargets is not null
            ? new[] { studentLogits, teacherTopProbs, trueTargets }
            : new[] { studentLogits, teacherTopProbs };

        return scope.RecordVariadic(
            LazyNodeType.Custom,
            "SparseTopKTailDistillationLoss",
            recordedInputs,
            Array.Empty<int>(),
            (eng, output) =>
            {
                var gpu = eng.Cast<DirectGpuTensorEngine>();
                using var __op = gpu.EnterGpuOp();
                var backend = gpu.GetBackend() ?? throw new InvalidOperationException("No GPU backend.");
                var kd = (IKnowledgeDistillationBackend)backend;
                node.RowStats ??= Tensor<float>.FromGpuBuffer(
                    backend,
                    backend.AllocateBuffer(KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows),
                    new[] { KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows },
                    Gpu.GpuTensorRole.Intermediate,
                    ownsBuffer: true);
                var stats = node.RowStats._gpuBuffer ?? throw new InvalidOperationException("The sparse distillation loss node lost its row statistics.");

                using var sBuf = gpu.GetOrAllocateBuffer(backend, recordedInputs[0]);
                using var qBuf = gpu.GetOrAllocateBuffer(backend, recordedInputs[1]);
                using var topIdxBuf = gpu.GetOrAllocateInt32IndexBuffer(backend, node.TopIndices, originalIndices: node.TopIndices, upperBound: cols);
                OwnedBuffer denseOwned = default;
                OwnedBuffer tgtIdxOwned = default;
                IGpuBuffer? denseBuf = null;
                IGpuBuffer? tgtIdxBuf = null;
                bool hasLabels = alpha > 0.0 && (recordedInputs.Length > 2 || node.TargetIndices is not null);

                try
                {
                    if (hasLabels)
                    {
                        if (recordedInputs.Length > 2)
                        {
                            denseOwned = gpu.GetOrAllocateBuffer(backend, recordedInputs[2]);
                            denseBuf = denseOwned.Buffer;
                        }
                        else if (node.TargetIndices is { } tgtIdx)
                        {
                            tgtIdxOwned = gpu.GetOrAllocateInt32IndexBuffer(backend, tgtIdx, originalIndices: tgtIdx);
                            tgtIdxBuf = tgtIdxOwned.Buffer;
                        }
                    }

                    var loss = AllocateFullyWrittenOutputBuffer(backend, 1);
                    bool ownsLoss = true;
                    try
                    {
                        if (!kd.TrySparseTopKDistillationLossForward(
                                sBuf.Buffer, qBuf.Buffer, topIdxBuf.Buffer, denseBuf, tgtIdxBuf, stats, loss.Buffer,
                                rows, cols, k, (float)temperature, hasLabels ? (float)alpha : 0f))
                        {
                            throw new NotSupportedException("The GPU backend declined fused sparse Top-K distillation forward.");
                        }

                        var tensor = gpu.DeferTensorResult<T>(backend, loss.Buffer, 1, Array.Empty<int>());
                        loss.RelinquishOwnership();
                        ownsLoss = false;
                        CopyResultInto(eng, tensor, output);
                    }
                    finally
                    {
                        if (ownsLoss) loss.Dispose();
                    }
                }
                finally
                {
                    denseOwned.Dispose();
                    tgtIdxOwned.Dispose();
                }
            },
            (gradOutput, inputs, _, _, engine, grads) =>
            {
                ExecuteSparseDistillationGpuBackward(gradOutput, inputs, engine, grads, node);
            },
            new object[] { node });
    }

    private Tensor<T>? TryExecuteSparseDistillationEagerGpu<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols,
        int k,
        double temperature,
        double alpha)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float)
            || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || Gpu.AutocastScope.IsEnabled
            || GraphMode.IsActive
            || !TryGetBackend(out var backend)
            || backend is not IKnowledgeDistillationBackend kd)
        {
            return null;
        }

        var sContig = studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous();
        var qContig = teacherTopProbs.IsContiguous ? teacherTopProbs : teacherTopProbs.Contiguous();
        var topIdxContig = (Tensor<int>)(teacherTopIndices.IsContiguous ? teacherTopIndices : teacherTopIndices.Contiguous());
        var dContig = trueTargets is null ? null : (trueTargets.IsContiguous ? trueTargets : trueTargets.Contiguous());
        var tgtIdxContig = trueTargetIndices is null ? null : (Tensor<int>)(trueTargetIndices.IsContiguous ? trueTargetIndices : trueTargetIndices.Contiguous());
        bool hasLabels = alpha > 0.0 && (dContig is not null || tgtIdxContig is not null);
        bool recording = DifferentiableOps.IsRecording<T>();

        OwnedBuffer denseOwned = default;
        OwnedBuffer tgtIdxOwned = default;
        OwnedBuffer scratchStats = default;
        Tensor<float>? savedStatsTensor = null;
        var lossBuf = default(OwnedBuffer);
        bool ownsLoss = false;

        try
        {
            using var sBuf = GetOrAllocateBuffer(backend, sContig);
            using var qBuf = GetOrAllocateBuffer(backend, qContig);
            using var topIdxBuf = GetOrAllocateInt32IndexBuffer(backend, topIdxContig, originalIndices: teacherTopIndices, upperBound: cols);
            IGpuBuffer? denseBuf = null;
            IGpuBuffer? tgtIdxBuf = null;

            if (hasLabels)
            {
                if (dContig is not null)
                {
                    denseOwned = GetOrAllocateBuffer(backend, dContig);
                    denseBuf = denseOwned.Buffer;
                }
                else if (tgtIdxContig is not null)
                {
                    tgtIdxOwned = GetOrAllocateInt32IndexBuffer(backend, tgtIdxContig, originalIndices: trueTargetIndices);
                    tgtIdxBuf = tgtIdxOwned.Buffer;
                }
            }

            int statsLen = KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows;
            IGpuBuffer statsBuffer;
            if (recording)
            {
                savedStatsTensor = Tensor<float>.FromGpuBuffer(
                    backend,
                    backend.AllocateBuffer(statsLen),
                    new[] { statsLen },
                    Gpu.GpuTensorRole.Intermediate,
                    ownsBuffer: true);
                statsBuffer = savedStatsTensor._gpuBuffer ?? throw new InvalidOperationException("Failed to allocate sparse rowStats.");
            }
            else
            {
                scratchStats = AllocateFullyWrittenOutputBuffer(backend, statsLen);
                statsBuffer = scratchStats.Buffer;
            }

            lossBuf = AllocateFullyWrittenOutputBuffer(backend, 1);
            ownsLoss = true;

            if (!kd.TrySparseTopKDistillationLossForward(
                    sBuf.Buffer, qBuf.Buffer, topIdxBuf.Buffer, denseBuf, tgtIdxBuf, statsBuffer, lossBuf.Buffer,
                    rows, cols, k, (float)temperature, hasLabels ? (float)alpha : 0f))
            {
                lossBuf.Dispose();
                ownsLoss = false;
                savedStatsTensor?.Dispose();
                return null;
            }

            var result = DeferTensorResult<T>(backend, lossBuf.Buffer, 1, Array.Empty<int>());
            lossBuf.RelinquishOwnership();
            ownsLoss = false;

            if (recording)
            {
                var snapTopIdx = SnapshotIndices(backend, topIdxContig);
                var snapTgtIdx = tgtIdxContig is not null && hasLabels ? SnapshotIndices(backend, tgtIdxContig) : null;
                var eagerNode = new SparseDistillationRecordedNode(rows, cols, k, temperature, alpha, snapTopIdx, snapTgtIdx)
                {
                    RowStats = savedStatsTensor
                };
                var tapeInputs = trueTargets is not null
                    ? new[] { studentLogits, teacherTopProbs, trueTargets }
                    : new[] { studentLogits, teacherTopProbs };
                DifferentiableOps.RecordIfActive(
                    "SparseTopKTailDistillationLoss",
                    result,
                    tapeInputs,
                    (gradOut, ins, _, _, eng, grads) => ExecuteSparseDistillationGpuBackward(gradOut, ins, eng, grads, eagerNode),
                    new object[] { eagerNode });
            }

            return result;
        }
        catch
        {
            if (ownsLoss) lossBuf.Dispose();
            savedStatsTensor?.Dispose();
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
        finally
        {
            scratchStats.Dispose();
            denseOwned.Dispose();
            tgtIdxOwned.Dispose();
        }
    }

    private static void ExecuteSparseDistillationGpuBackward<T>(
        Tensor<T> gradOutput,
        Tensor<T>[] inputs,
        IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads,
        SparseDistillationRecordedNode node)
    {
        var student = inputs[0];
        var topProbs = inputs[1];
        var denseTargets = inputs.Length > 2 ? inputs[2] : null;

        if (BackwardFunctions<T>.TryCompositeBackward(
                gradOutput,
                inputs,
                engine,
                grads,
                e => CpuEngine.SparseTopKTailDistillationLossDecomposed(
                    e, student, topProbs, node.TopIndices, denseTargets, node.TargetIndices, node.Temperature, node.Alpha)))
        {
            return;
        }

        bool needStudent = DifferentiableOps.IsGradientRequired(student);
        bool needTopProbs = DifferentiableOps.IsGradientRequired(topProbs);
        bool hasLabels = node.Alpha > 0.0 && (denseTargets is not null || node.TargetIndices is not null);
        bool needTargets = hasLabels && denseTargets is not null && DifferentiableOps.IsGradientRequired(denseTargets);
        if (!needStudent && !needTopProbs && !needTargets)
            return;

        // If teacherTopProbs itself requires gradient, compute its exact analytical gradient via a lightweight nested tape
        // over the decomposed graph while still executing the student gradient via the fused GPU kernel below.
        if (needTopProbs)
        {
            using var nested = new GradientTape<T>();
            var comp = CpuEngine.SparseTopKTailDistillationLossDecomposed(
                engine, engine.StopGradient(student), topProbs, node.TopIndices,
                denseTargets is null ? null : engine.StopGradient(denseTargets),
                node.TargetIndices, node.Temperature, node.Alpha);
            var subGrads = nested.ComputeGradients(
                comp,
                new[] { topProbs },
                createGraph: false,
                seedOverride: new[] { new System.Collections.Generic.KeyValuePair<Tensor<T>, Tensor<T>>(comp, gradOutput) });
            if (subGrads.TryGetValue(topProbs, out var dq) && dq is not null)
                DifferentiableOps.AccumulateGrad(grads, topProbs, dq, engine);
        }

        if (needTargets && denseTargets is not null)
        {
            int classAxis = student.Rank - 1;
            var numOps = Helpers.MathHelper.GetNumericOperations<T>();
            var negHardScale = engine.TensorMultiplyScalar(
                engine.Reshape(gradOutput, new[] { 1 }),
                numOps.FromDouble(-node.Alpha / node.Rows));
            var ones = Enumerable.Repeat(1, student.Rank).ToArray();
            var dTargets = engine.TensorMultiply(
                engine.TensorLogSoftmax(student, classAxis),
                engine.TensorBroadcastTo(engine.Reshape(negHardScale, ones), (int[])denseTargets._shape.Clone()));
            DifferentiableOps.AccumulateGrad(grads, denseTargets, dTargets, engine);
        }

        if (!needStudent)
            return;

        var gpu = engine.Cast<DirectGpuTensorEngine>();
        using var __gpuOp = gpu.EnterGpuOp();
        var backend = gpu.GetBackend() ?? throw new InvalidOperationException("No GPU backend.");
        var kd = (IKnowledgeDistillationBackend)backend;
        var stats = node.RowStats?._gpuBuffer ?? throw new InvalidOperationException("The sparse distillation loss backward ran before forward.");

        var sContig = student.IsContiguous ? student : student.Contiguous();
        var qContig = topProbs.IsContiguous ? topProbs : topProbs.Contiguous();
        var topIdxContig = (Tensor<int>)(node.TopIndices.IsContiguous ? node.TopIndices : node.TopIndices.Contiguous());
        var gContig = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();

        using var sBuf = gpu.GetOrAllocateBuffer(backend, sContig);
        using var qBuf = gpu.GetOrAllocateBuffer(backend, qContig);
        using var topIdxBuf = gpu.GetOrAllocateInt32IndexBuffer(backend, topIdxContig, originalIndices: node.TopIndices, upperBound: node.Cols);
        using var gBuf = gpu.GetOrAllocateBuffer(backend, gContig);

        OwnedBuffer denseOwned = default;
        OwnedBuffer tgtIdxOwned = default;
        IGpuBuffer? denseBuf = null;
        IGpuBuffer? tgtIdxBuf = null;

        try
        {
            if (hasLabels)
            {
                if (denseTargets is not null)
                {
                    var dContig = denseTargets.IsContiguous ? denseTargets : denseTargets.Contiguous();
                    denseOwned = gpu.GetOrAllocateBuffer(backend, dContig);
                    denseBuf = denseOwned.Buffer;
                }
                else if (node.TargetIndices is { } tgtIdx)
                {
                    var iContig = (Tensor<int>)(tgtIdx.IsContiguous ? tgtIdx : tgtIdx.Contiguous());
                    tgtIdxOwned = gpu.GetOrAllocateInt32IndexBuffer(backend, iContig, originalIndices: tgtIdx);
                    tgtIdxBuf = tgtIdxOwned.Buffer;
                }
            }

            var into = DifferentiableOps.PeekDirectDeviceGradTarget(grads, student, engine, out bool add);
            var target = gpu.ResolveDirectGradTarget(backend, into, student.Length, sBuf.Buffer, qBuf.Buffer, gBuf.Buffer);
            if (into is not null
                && target is not null
                && target.Handle != stats.Handle
                && target.Handle != topIdxBuf.Buffer.Handle
                && (denseBuf is null || target.Handle != denseBuf.Handle)
                && (tgtIdxBuf is null || target.Handle != tgtIdxBuf.Handle))
            {
                if (!kd.TrySparseTopKDistillationLossBackward(
                        sBuf.Buffer, qBuf.Buffer, topIdxBuf.Buffer, denseBuf, tgtIdxBuf, stats, gBuf.Buffer, target,
                        node.Rows, node.Cols, node.K, (float)node.Temperature, hasLabels ? (float)node.Alpha : 0f, add))
                {
                    throw new NotSupportedException("The GPU backend declined fused sparse Top-K distillation backward.");
                }
                into.IncrementVersion();
                gpu.BindResidentBuffer(into, target, backend);
                DifferentiableOps.CommitDirectGradWrite(grads, student, into);
                return;
            }

            var dz = AllocateFullyWrittenOutputBuffer(backend, student.Length);
            bool ownsDz = true;
            try
            {
                if (!kd.TrySparseTopKDistillationLossBackward(
                        sBuf.Buffer, qBuf.Buffer, topIdxBuf.Buffer, denseBuf, tgtIdxBuf, stats, gBuf.Buffer, dz.Buffer,
                        node.Rows, node.Cols, node.K, (float)node.Temperature, hasLabels ? (float)node.Alpha : 0f, add: false))
                {
                    throw new NotSupportedException("The GPU backend declined fused sparse Top-K distillation backward.");
                }
                var grad = gpu.DeferTensorResult<T>(backend, dz.Buffer, student.Length, (int[])student._shape.Clone());
                dz.RelinquishOwnership();
                ownsDz = false;
                DifferentiableOps.AccumulateGrad(grads, student, grad, engine);
            }
            finally
            {
                if (ownsDz) dz.Dispose();
            }
        }
        finally
        {
            denseOwned.Dispose();
            tgtIdxOwned.Dispose();
        }
    }

    // =====================================================================
    // Fused TemperatureSoftmaxTopK (GraphMode + Eager GPU)
    // =====================================================================

    private bool TryRecordTemperatureSoftmaxTopKGpu<T>(
        Tensor<T> logits,
        int rows,
        int cols,
        int k,
        double temperature,
        int[] outShape,
        out Tensor<T>? topProbs,
        out Tensor<int>? topIndices)
    {
        topProbs = null;
        topIndices = null;
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float)
            || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || Gpu.AutocastScope.IsEnabled
            || GraphMode.Current is not { } scope
            || PlacementBackend is not IKnowledgeDistillationBackend
            || !logits.IsContiguous
            || !scope.BindEngine(this))
        {
            return false;
        }

        int outLen = checked(rows * k);
        var indicesHolder = new Tensor<int>((int[])outShape.Clone());
        var probs = scope.RecordVariadic(
            LazyNodeType.Custom,
            "TemperatureSoftmaxTopK",
            new[] { logits },
            outShape,
            (eng, output) =>
            {
                var gpu = eng.Cast<DirectGpuTensorEngine>();
                using var __op = gpu.EnterGpuOp();
                var backend = gpu.GetBackend() ?? throw new InvalidOperationException("No GPU backend.");
                var kd = (IKnowledgeDistillationBackend)backend;

                using var inBuf = gpu.GetOrAllocateBuffer(backend, logits);
                var pBuf = AllocateFullyWrittenOutputBuffer(backend, outLen);
                bool ownsP = true;
                try
                {
                    IGpuBuffer idxDest;
                    if (indicesHolder._gpuBuffer is { } existingIdx
                        && indicesHolder._gpuBufferContainsRawInt32
                        && existingIdx.SizeInBytes >= (long)outLen * sizeof(int)
                        && existingIdx.Handle != inBuf.Buffer.Handle
                        && existingIdx.Handle != pBuf.Buffer.Handle)
                    {
                        idxDest = existingIdx;
                    }
                    else
                    {
                        var freshIdx = backend.AllocateBuffer(outLen);
                        gpu.BindResidentRawInt32Buffer(indicesHolder, freshIdx, backend);
                        idxDest = freshIdx;
                    }

                    if (!kd.TryTemperatureSoftmaxTopK(inBuf.Buffer, pBuf.Buffer, idxDest, rows, cols, k, (float)temperature))
                        throw new NotSupportedException("The GPU backend declined fused TemperatureSoftmaxTopK.");

                    indicesHolder.IncrementVersion();
                    var pTensor = gpu.DeferTensorResult<T>(backend, pBuf.Buffer, outLen, (int[])outShape.Clone());
                    pBuf.RelinquishOwnership();
                    ownsP = false;
                    CopyResultInto(eng, pTensor, output);
                }
                finally
                {
                    if (ownsP) pBuf.Dispose();
                }
            },
            null,
            new object[] { temperature, k });

        topProbs = probs;
        topIndices = indicesHolder;
        return true;
    }

    private void BindResidentRawInt32Buffer(Tensor<int> tensor, IGpuBuffer buffer, IDirectGpuBackend backend)
    {
        BindResidentBuffer(tensor, buffer, backend);
        tensor._gpuBufferContainsRawInt32 = true;
    }

    private bool TryExecuteTemperatureSoftmaxTopKEagerGpu<T>(
        Tensor<T> logits,
        int rows,
        int cols,
        int k,
        double temperature,
        int[] outShape,
        out Tensor<T>? topProbs,
        out Tensor<int>? topIndices)
    {
        topProbs = null;
        topIndices = null;
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float)
            || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || Gpu.AutocastScope.IsEnabled
            || GraphMode.IsActive
            || !TryGetBackend(out var backend)
            || backend is not IKnowledgeDistillationBackend kd)
        {
            return false;
        }

        int outLen = checked(rows * k);
        var zContig = logits.IsContiguous ? logits : logits.Contiguous();
        var pBuf = default(OwnedBuffer);
        var iBuf = default(OwnedBuffer);
        bool ownsP = false;
        bool ownsI = false;

        try
        {
            using var inBuf = GetOrAllocateBuffer(backend, zContig);
            pBuf = AllocateFullyWrittenOutputBuffer(backend, outLen);
            ownsP = true;
            iBuf = AllocateFullyWrittenOutputBuffer(backend, outLen);
            ownsI = true;

            if (!kd.TryTemperatureSoftmaxTopK(inBuf.Buffer, pBuf.Buffer, iBuf.Buffer, rows, cols, k, (float)temperature))
            {
                pBuf.Dispose();
                ownsP = false;
                iBuf.Dispose();
                ownsI = false;
                return false;
            }

            topProbs = DeferTensorResult<T>(backend, pBuf.Buffer, outLen, outShape);
            pBuf.RelinquishOwnership();
            ownsP = false;

            topIndices = Tensor<int>.FromGpuBuffer(
                backend,
                iBuf.Buffer,
                (int[])outShape.Clone(),
                Gpu.GpuTensorRole.Intermediate,
                ownsBuffer: true,
                bufferContainsRawInt32: true);
            iBuf.RelinquishOwnership();
            ownsI = false;
            return true;
        }
        catch
        {
            if (ownsP) pBuf.Dispose();
            if (ownsI) iBuf.Dispose();
            if (ThrowOnGpuKernelFallback) throw;
            return false;
        }
    }
}
