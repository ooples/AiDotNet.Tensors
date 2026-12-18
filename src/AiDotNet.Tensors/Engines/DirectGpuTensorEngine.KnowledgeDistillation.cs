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
    private abstract class FullDistillationNodeBase : ISavedStateTensorContainer
    {
        protected FullDistillationNodeBase(
            int rows,
            int cols,
            double temperature,
            double alpha,
            bool hasDenseTargets,
            Tensor<int>? targetIndices)
        {
            Rows = rows;
            Cols = cols;
            Temperature = temperature;
            Alpha = alpha;
            HasDenseTargets = hasDenseTargets;
            TargetIndices = targetIndices;
        }

        public int Rows { get; private set; }
        public int Cols { get; private set; }
        public double Temperature { get; }
        public double Alpha { get; }
        public bool HasDenseTargets { get; }
        public Tensor<int>? TargetIndices { get; }
        public Tensor<float>? RowStats { get; set; }

        public void UpdateShape(int rows, int cols)
        {
            Rows = rows;
            Cols = cols;
        }

        public IReadOnlyList<object> SavedStateValues
        {
            get
            {
                if (RowStats is not null && TargetIndices is not null)
                    return new object[] { RowStats, TargetIndices };
                if (RowStats is not null)
                    return new object[] { RowStats };
                if (TargetIndices is not null)
                    return new object[] { TargetIndices };
                return Array.Empty<object>();
            }
        }
    }

    private sealed class GraphFullDistillationNode : FullDistillationNodeBase
    {
        public GraphFullDistillationNode(
            int rows,
            int cols,
            double temperature,
            double alpha,
            bool hasDenseTargets,
            Tensor<int>? targetIndices)
            : base(rows, cols, temperature, alpha, hasDenseTargets, targetIndices)
        {
        }
    }

    private sealed class EagerFullDistillationNode : FullDistillationNodeBase, IOwnedSavedStateTensorContainer
    {
        public EagerFullDistillationNode(
            int rows,
            int cols,
            double temperature,
            double alpha,
            bool hasDenseTargets,
            Tensor<int>? targetIndices)
            : base(rows, cols, temperature, alpha, hasDenseTargets, targetIndices)
        {
        }
    }

    private abstract class SparseDistillationNodeBase : ISavedStateTensorContainer
    {
        protected SparseDistillationNodeBase(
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
        }

        public int Rows { get; private set; }
        public int Cols { get; private set; }
        public int K { get; private set; }
        public double Temperature { get; }
        public double Alpha { get; }
        public bool HasDenseTargets { get; }
        public Tensor<int> TopIndices { get; }
        public Tensor<int>? TargetIndices { get; }
        public Tensor<float>? RowStats { get; set; }

        public void UpdateShape(int rows, int cols, int k)
        {
            Rows = rows;
            Cols = cols;
            K = k;
        }

        public IReadOnlyList<object> SavedStateValues
        {
            get
            {
                if (RowStats is not null && TargetIndices is not null)
                    return new object[] { RowStats, TopIndices, TargetIndices };
                if (RowStats is not null)
                    return new object[] { RowStats, TopIndices };
                if (TargetIndices is not null)
                    return new object[] { TopIndices, TargetIndices };
                return new object[] { TopIndices };
            }
        }
    }

    private sealed class GraphSparseDistillationNode : SparseDistillationNodeBase
    {
        public GraphSparseDistillationNode(
            int rows,
            int cols,
            int k,
            double temperature,
            double alpha,
            bool hasDenseTargets,
            Tensor<int> topIndices,
            Tensor<int>? targetIndices)
            : base(rows, cols, k, temperature, alpha, hasDenseTargets, topIndices, targetIndices)
        {
        }
    }

    private sealed class EagerSparseDistillationNode : SparseDistillationNodeBase, IOwnedSavedStateTensorContainer
    {
        public EagerSparseDistillationNode(
            int rows,
            int cols,
            int k,
            double temperature,
            double alpha,
            bool hasDenseTargets,
            Tensor<int> topIndices,
            Tensor<int>? targetIndices)
            : base(rows, cols, k, temperature, alpha, hasDenseTargets, topIndices, targetIndices)
        {
        }
    }

    private IGpuBuffer? PrepareInlineDistillationAccumulator<T>(IDirectGpuBackend backend, Tensor<T>? accumulator)
        => backend is IKnowledgeDistillationBackend { AccumulatesComponentsInForward: true } && accumulator is Tensor<float> acc
            ? EnsureDistillationAccumulatorResident(backend, acc) : null;

    // Adds the per-row components the forward kernel wrote at rowStats[componentOffset..] into the caller's accumulator.
    // The accumulator becomes (or stays) device-resident and is summed by a device kernel, so a training loop that reads
    // it once per log interval pays one 24-byte download per interval rather than a synchronization per step.
    private void AccumulateDistillationComponentsGpu<T>(
        IDirectGpuBackend backend,
        IKnowledgeDistillationBackend kd,
        IGpuBuffer rowStats,
        int componentOffset,
        int rows,
        Tensor<T> accumulator,
        IGpuBuffer? inlineAccumulator)
    {
        if (accumulator is Tensor<float> accF && (inlineAccumulator ?? EnsureDistillationAccumulatorResident(backend, accF)) is { } accBuf
            && (inlineAccumulator is not null || kd.TryAccumulateDistillationComponents(rowStats, componentOffset, rows, accBuf)))
        {
            accF.IncrementVersion();
            BindResidentBuffer(accF, accBuf, backend);
            if (!ResidentStepActive)
                StampInPlaceGpuBuffer(accF, backend, accBuf);
            return;
        }

        // The backend has no accumulate kernel: read the per-row components the forward kernel already wrote.
        var all = backend.DownloadBuffer(rowStats);
        var comps = new float[checked(rows * DistillationLossComponents.Count)];
        Array.Copy(all, componentOffset, comps, 0, comps.Length);
        AddDistillationComponentRows(this, comps, rows, accumulator);
    }

    // The component accumulator lives on the device from its first use: its current host values move to a buffer it
    // owns, after which every step adds into that buffer and only a host read downloads it.
    internal IGpuBuffer? EnsureDistillationAccumulatorResident(Tensor<float> accumulator)
    {
        using var lease = EnterGpuOp();
        return TryGetBackend(out var backend) ? EnsureDistillationAccumulatorResident(backend, accumulator) : null;
    }

    private IGpuBuffer? EnsureDistillationAccumulatorResident(IDirectGpuBackend backend, Tensor<float> accumulator)
    {
        if (!accumulator.IsContiguous || IsPartialView(accumulator))
            return null;
        accumulator.EnsureOwnedForDeviceWrite();
        var accBuf = ResolveResidentBufferNoUpload(backend, accumulator, DistillationLossComponents.Count, includePersistentWeightCache: false);
        if (accBuf is not null)
            return accBuf;
        var hostValues = accumulator.ToArray();
        // The accumulator survives its compiled action, so its storage must own a persistent allocation.
        using var fresh = new OwnedBuffer(AllocateReclaiming(backend, b => b.AllocateBuffer(hostValues)), ownsBuffer: true);
        accBuf = fresh.Buffer;
        var priorOwner = accumulator._storage.ReplaceGpuBufferOwner(accBuf);
        fresh.RelinquishOwnership();
        if (priorOwner is IGpuBuffer previous)
            ReleaseAfterQueuedWork(previous);
        else
            priorOwner?.Dispose();
        BindResidentBuffer(accumulator, accBuf, backend);
        // The storage owns the buffer, so releasing this engine must download the sums and drop that ownership first,
        // as for every other device result it hands out.
        if (_ownsDirectGpu) _ownedResults.Add(accumulator._storage, backend);
        return accBuf;
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorDistillationKlCrossEntropy<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha)
        => DistillationKlCrossEntropyGpuCore(
            studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha, componentAccumulator: null);

    /// <inheritdoc/>
    public override Tensor<T> TensorDistillationKlCrossEntropy<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets = null,
        Tensor<int>? trueTargetIndices = null,
        double temperature = 1.0,
        double alpha = 0.0,
        Tensor<T>? componentAccumulator = null)
        => componentAccumulator is null
            ? TensorDistillationKlCrossEntropy(studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha)
            : DistillationKlCrossEntropyGpuCore(studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha, componentAccumulator);

    private Tensor<T> DistillationKlCrossEntropyGpuCore<T>(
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

        if (TryRecordFullDistillationGpu(studentLogits, teacherLogits, trueTargets, trueTargetIndices, rows, cols, temperature, alpha, componentAccumulator) is { } recorded)
            return recorded;

        if (TryExecuteFullDistillationEagerGpu(studentLogits, teacherLogits, trueTargets, trueTargetIndices, rows, cols, temperature, alpha, componentAccumulator) is { } eager)
            return eager;

        return DistillationKlCrossEntropyCpuCore(studentLogits, teacherLogits, trueTargets, trueTargetIndices, temperature, alpha, componentAccumulator);
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorSparseTopKTailDistillationLoss<T>(
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha)
        => SparseTopKTailDistillationLossGpuCore(
            studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha,
            componentAccumulator: null);

    /// <inheritdoc/>
    public override Tensor<T> TensorSparseTopKTailDistillationLoss<T>(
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
            : SparseTopKTailDistillationLossGpuCore(
                studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha, componentAccumulator);

    private Tensor<T> SparseTopKTailDistillationLossGpuCore<T>(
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

        if (TryRecordSparseDistillationGpu(studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, rows, cols, k, temperature, alpha, componentAccumulator) is { } recorded)
            return recorded;

        if (TryExecuteSparseDistillationEagerGpu(studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, rows, cols, k, temperature, alpha, componentAccumulator) is { } eager)
            return eager;

        using var fallbackLease = EnterGpuOp();
        if (typeof(T) == typeof(float) && TryGetBackend(out _))
        {
            // Keep large-K (k > 256) sparse distillation executing on the GPU via composed device ops.
            return SparseTopKTailDistillationLossDecomposed(
                this, studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha,
                componentAccumulator);
        }

        return SparseTopKTailDistillationLossCpuCore(
            studentLogits, teacherTopProbs, teacherTopIndices, trueTargets, trueTargetIndices, temperature, alpha,
            componentAccumulator);
    }

    /// <inheritdoc/>
    public override (Tensor<T> TopProbs, Tensor<int> TopIndices) TensorTemperatureSoftmaxTopK<T>(
        Tensor<T> logits,
        double temperature,
        int k)
    {
        ValidateTemperatureSoftmaxTopK(logits, temperature, k, out int rows, out int cols, out int[] outShape);

        if (!GraphMode.IsActive && DifferentiableOps.IsRecording<T>())
            return TemperatureSoftmaxTopKDecomposed(this, logits, temperature, k);

        if (TryRecordTemperatureSoftmaxTopKGpu(logits, rows, cols, k, temperature, outShape) is { } recorded)
            return recorded;

        if (TryExecuteTemperatureSoftmaxTopKEagerGpu(logits, rows, cols, k, temperature, outShape) is { } eager)
            return eager;

        if (typeof(T) == typeof(float) && TryGetBackend(out _))
            return TemperatureSoftmaxTopKDecomposed(this, logits, temperature, k);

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
        double alpha,
        Tensor<T>? componentAccumulator)
    {
        using var __gpuOp = EnterGpuOp();
        // Distillation losses stay FP32 under AutocastScope (matching AutocastScope's allowlist);
        // GetOrAllocateBuffer widens any FP16-tagged resident input to FP32 before kernel dispatch.
        if (typeof(T) != typeof(float)
            || GraphMode.Current is not { } scope
            || PlacementBackend is not IKnowledgeDistillationBackend
            || !scope.BindEngine(this))
        {
            return null;
        }

        if (trueTargetIndices is not null && HasResidentIndexStorage(trueTargetIndices) && TryGetBackend(out var prepBackend))
            PrepareResidentIndexForCompiledStep(prepBackend, trueTargetIndices);

        var refreshTargetIdx = trueTargetIndices is null
            ? null
            : CaptureIndexProducers(trueTargetIndices, "DistillationKlCrossEntropy");
        bool hasDenseTargets = trueTargets is not null;
        var node = new GraphFullDistillationNode(rows, cols, temperature, alpha, hasDenseTargets, trueTargetIndices);

        var operands = hasDenseTargets && trueTargets is not null
            ? new List<Tensor<T>> { studentLogits, teacherLogits, trueTargets }
            : new List<Tensor<T>> { studentLogits, teacherLogits };
        int diffCount = operands.Count;
        DependOnIndexTensor(scope, trueTargetIndices, operands);
        var recordedInputs = operands.ToArray();

        return RecordDistillationLoss(scope, "DistillationKlCrossEntropy", recordedInputs, componentAccumulator, diffCount,
            (eng, output) =>
            {
                refreshTargetIdx?.Invoke(eng);
                var gpu = eng.Cast<DirectGpuTensorEngine>();
                using var __op = gpu.EnterGpuOp();
                var backend = gpu.GetBackend() ?? throw new InvalidOperationException("No GPU backend.");
                var kd = (IKnowledgeDistillationBackend)backend;

                int liveCols = recordedInputs[0]._shape[recordedInputs[0].Rank - 1];
                int liveRows = recordedInputs[0].Length / liveCols;
                node.UpdateShape(liveRows, liveCols);
                if (node.TargetIndices is { } hostCheckIdx && IsEagerHostReadable(hostCheckIdx))
                    ValidateHostTargetIndices(hostCheckIdx, liveRows, liveCols);

                int componentOffset = componentAccumulator is null ? 0 : checked(KnowledgeDistillationKernelLimits.FullRowStatsStride * liveRows);
                int requiredStatsLen = componentAccumulator is null
                    ? checked(KnowledgeDistillationKernelLimits.FullRowStatsStride * liveRows)
                    : checked(componentOffset + KnowledgeDistillationKernelLimits.ComponentStride * liveRows);
                if (node.RowStats is null || node.RowStats.Length < requiredStatsLen || node.RowStats._gpuBuffer is null)
                {
                    node.RowStats?.Dispose();
                    node.RowStats = Tensor<float>.FromGpuBuffer(
                        backend,
                        backend.AllocateBuffer(requiredStatsLen),
                        new[] { requiredStatsLen },
                        Gpu.GpuTensorRole.Intermediate,
                        ownsBuffer: true);
                }
                var stats = node.RowStats._gpuBuffer ?? throw new InvalidOperationException("The distillation loss node lost its row statistics.");

                var sContig = recordedInputs[0].IsContiguous ? recordedInputs[0] : recordedInputs[0].Contiguous();
                var tContig = recordedInputs[1].IsContiguous ? recordedInputs[1] : recordedInputs[1].Contiguous();
                var dInput = node.HasDenseTargets ? recordedInputs[2] : null;
                var dContig = dInput is null ? null : (dInput.IsContiguous ? dInput : dInput.Contiguous());
                var iContig = node.TargetIndices is null
                    ? null
                    : (node.TargetIndices.IsContiguous ? node.TargetIndices : node.TargetIndices.Contiguous());

                bool hasLabels = alpha > 0.0 && (dContig is not null || iContig is not null);
                using var sBuf = gpu.GetOrAllocateBuffer(backend, sContig);
                using var tBuf = gpu.GetOrAllocateBuffer(backend, tContig);
                using var denseOwned = hasLabels && dContig is not null ? gpu.GetOrAllocateBuffer(backend, dContig) : default;
                using var idxOwned = hasLabels && dContig is null && iContig is not null
                    ? gpu.GetOrAllocateInt32IndexBuffer(backend, iContig, originalIndices: node.TargetIndices)
                    : default;
                IGpuBuffer? denseBuf = hasLabels && dContig is not null ? denseOwned.Buffer : null;
                IGpuBuffer? idxBuf = hasLabels && dContig is null && iContig is not null ? idxOwned.Buffer : null;

                using var loss = AllocateFullyWrittenOutputBuffer(backend, 1);
                var inlineAccumulator = gpu.PrepareInlineDistillationAccumulator(backend, componentAccumulator);
                if (!kd.TryDistillationLossForward(
                        sBuf.Buffer, tBuf.Buffer, denseBuf, idxBuf, stats, loss.Buffer,
                        liveRows, liveCols, (float)temperature, hasLabels ? (float)alpha : 0f, componentOffset, inlineAccumulator))
                {
                    throw new NotSupportedException("The GPU backend declined fused full-vocabulary distillation forward.");
                }
                if (componentAccumulator is not null)
                    gpu.AccumulateDistillationComponentsGpu(backend, kd, stats, componentOffset, liveRows, componentAccumulator, inlineAccumulator);

                var tensor = gpu.DeferTensorResult<T>(backend, loss.Buffer, 1, Array.Empty<int>());
                loss.RelinquishOwnership();
                CopyResultInto(eng, tensor, output);
            },
            ExecuteFullDistillationGpuBackwardEntry<T>,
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
        double alpha,
        Tensor<T>? componentAccumulator)
    {
        using var __gpuOp = EnterGpuOp();
        // Distillation losses stay FP32 under AutocastScope; GetOrAllocateBuffer widens FP16-tagged inputs.
        if (typeof(T) != typeof(float)
            || GraphMode.IsActive
            || !TryGetBackend(out var backend)
            || backend is not IKnowledgeDistillationBackend kd)
        {
            return null;
        }

        var sContig = studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous();
        var tContig = teacherLogits.IsContiguous ? teacherLogits : teacherLogits.Contiguous();
        var dContig = trueTargets is null ? null : (trueTargets.IsContiguous ? trueTargets : trueTargets.Contiguous());
        var iContig = trueTargetIndices is null ? null : (trueTargetIndices.IsContiguous ? trueTargetIndices : trueTargetIndices.Contiguous());
        bool hasLabels = alpha > 0.0 && (dContig is not null || iContig is not null);
        bool recording = DifferentiableOps.IsRecording<T>();

        Tensor<float>? savedStatsTensor = null;
        bool publishedSavedStats = false;
        bool accumulationStarted = false;
        Tensor<int>? snapIndices = null;

        try
        {
            using var sBuf = GetOrAllocateBuffer(backend, sContig);
            using var tBuf = GetOrAllocateBuffer(backend, tContig);
            using var denseOwned = hasLabels && dContig is not null ? GetOrAllocateBuffer(backend, dContig) : default;
            using var idxOwned = hasLabels && dContig is null && iContig is not null
                ? GetOrAllocateInt32IndexBuffer(backend, iContig, originalIndices: trueTargetIndices)
                : default;
            IGpuBuffer? denseBuf = hasLabels && dContig is not null ? denseOwned.Buffer : null;
            IGpuBuffer? idxBuf = hasLabels && dContig is null && iContig is not null ? idxOwned.Buffer : null;

            int componentOffset = componentAccumulator is null ? 0 : checked(KnowledgeDistillationKernelLimits.FullRowStatsStride * rows);
            int statsLen = componentAccumulator is null
                ? checked(KnowledgeDistillationKernelLimits.FullRowStatsStride * rows)
                : checked(componentOffset + KnowledgeDistillationKernelLimits.ComponentStride * rows);
            using var scratchStats = recording ? default : AllocateFullyWrittenOutputBuffer(backend, statsLen);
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
                statsBuffer = scratchStats.Buffer;
            }

            using var lossBuf = AllocateFullyWrittenOutputBuffer(backend, 1);
            if (recording)
            {
                snapIndices = iContig is not null && hasLabels ? SnapshotIndices(backend, iContig) : null;
            }
            var inlineAccumulator = PrepareInlineDistillationAccumulator(backend, componentAccumulator);
            accumulationStarted = inlineAccumulator is not null;
            if (!kd.TryDistillationLossForward(
                    sBuf.Buffer, tBuf.Buffer, denseBuf, idxBuf, statsBuffer, lossBuf.Buffer,
                    rows, cols, (float)temperature, hasLabels ? (float)alpha : 0f, componentOffset, inlineAccumulator))
            {
                return null;
            }

            if (componentAccumulator is not null)
            {
                accumulationStarted = true;
                AccumulateDistillationComponentsGpu(backend, kd, statsBuffer, componentOffset, rows, componentAccumulator, inlineAccumulator);
            }

            var result = DeferTensorResult<T>(backend, lossBuf.Buffer, 1, Array.Empty<int>());
            lossBuf.RelinquishOwnership();

            if (recording)
            {
                var eagerNode = new EagerFullDistillationNode(
                    rows, cols, temperature, alpha, trueTargets is not null, snapIndices)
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
                    ExecuteFullDistillationGpuBackwardEntry<T>,
                    new object[] { eagerNode });
                publishedSavedStats = true;
            }

            return result;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException && !accumulationStarted)
        {
            if (ThrowOnGpuKernelFallback) throw;
            GpuLaunchProbe.OnFallback("TensorDistillationKlCrossEntropy", ex);
            return null;
        }
        finally
        {
            if (!publishedSavedStats)
            {
                snapIndices?.Dispose();
                savedStatsTensor?.Dispose();
            }
        }
    }

    private static void ExecuteFullDistillationGpuBackwardEntry<T>(
        Tensor<T> gradOutput,
        Tensor<T>[] inputs,
        Tensor<T> output,
        object[] savedState,
        IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        ExecuteFullDistillationGpuBackward(gradOutput, inputs, engine, grads, (FullDistillationNodeBase)savedState[0]);
    }

    private static void ExecuteFullDistillationGpuBackward<T>(
        Tensor<T> gradOutput,
        Tensor<T>[] inputs,
        IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads,
        FullDistillationNodeBase node)
    {
        var student = inputs[0];
        var teacher = inputs[1];
        var denseTargets = node.HasDenseTargets && inputs.Length > 2 ? inputs[2] : null;
        var diffInputs = denseTargets is not null
            ? new[] { student, teacher, denseTargets }
            : new[] { student, teacher };

        if (BackwardFunctions<T>.TryCompositeBackward(
                gradOutput,
                diffInputs,
                engine,
                grads,
                e => DistillationKlCrossEntropyDecomposed(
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

        int cols = student._shape[student.Rank - 1];
        int rows = student.Length / cols;
        int classAxis = student.Rank - 1;
        var numOps = Helpers.MathHelper.GetNumericOperations<T>();

        // Secondary gradients (when teacherLogits or soft trueTargets are themselves trainable) use device-resident ops
        // with pre-shifted temperature scaling and zero-probability masking so FLT_MAX / T and 0 * (-Inf) never produce NaN.
        if (needTeacher)
        {
            double softWeight = hasLabels ? (1.0 - node.Alpha) : 1.0;
            var stuLog = TemperatureScaledLogSoftmaxSafe(engine, student, node.Temperature, classAxis);
            var teaLog = TemperatureScaledLogSoftmaxSafe(engine, teacher, node.Temperature, classAxis);
            var teaSoft = engine.TensorExp(teaLog);
            var zero = Tensor<T>.CreateDefault((int[])teacher._shape.Clone(), numOps.Zero);
            var posTea = engine.TensorGreaterThan(teaSoft, zero);
            var safeDelta = engine.TensorWhere(posTea, engine.TensorSubtract(teaLog, stuLog), zero);
            var rowKl = engine.ReduceSum(engine.TensorMultiply(teaSoft, safeDelta), new[] { classAxis }, keepDims: true);
            var centered = engine.TensorWhere(
                posTea,
                engine.TensorSubtract(safeDelta, engine.TensorBroadcastTo(rowKl, (int[])teacher._shape.Clone())),
                zero);
            var scaleScalar = engine.TensorMultiplyScalar(
                engine.Reshape(gradOutput, new[] { 1 }),
                numOps.FromDouble(softWeight * node.Temperature / rows));
            var ones = Enumerable.Repeat(1, student.Rank).ToArray();
            var dTeacher = engine.TensorMultiply(
                engine.TensorMultiply(teaSoft, centered),
                engine.TensorBroadcastTo(engine.Reshape(scaleScalar, ones), (int[])teacher._shape.Clone()));
            DifferentiableOps.AccumulateGrad(grads, teacher, dTeacher, engine);
        }

        if (hasLabels && denseTargets is not null && DifferentiableOps.IsGradientRequired(denseTargets))
        {
            var negHardScale = engine.TensorMultiplyScalar(
                engine.Reshape(gradOutput, new[] { 1 }),
                numOps.FromDouble(-node.Alpha / rows));
            var ones = Enumerable.Repeat(1, student.Rank).ToArray();
            var stuHardLog = TemperatureScaledLogSoftmaxSafe(engine, student, 1.0, classAxis);
            var dTargets = engine.TensorMultiply(
                stuHardLog,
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
        var dContig = hasLabels && denseTargets is not null
            ? (denseTargets.IsContiguous ? denseTargets : denseTargets.Contiguous())
            : null;
        var iContig = hasLabels && denseTargets is null && node.TargetIndices is { } rawTgt
            ? (rawTgt.IsContiguous ? rawTgt : rawTgt.Contiguous())
            : null;

        using var sBuf = gpu.GetOrAllocateBuffer(backend, sContig);
        using var tBuf = gpu.GetOrAllocateBuffer(backend, tContig);
        using var gBuf = gpu.GetOrAllocateBuffer(backend, gContig);
        using var denseOwned = dContig is not null ? gpu.GetOrAllocateBuffer(backend, dContig) : default;
        using var idxOwned = iContig is not null
            ? gpu.GetOrAllocateInt32IndexBuffer(backend, iContig, originalIndices: node.TargetIndices)
            : default;
        IGpuBuffer? denseBuf = dContig is not null ? denseOwned.Buffer : null;
        IGpuBuffer? idxBuf = iContig is not null ? idxOwned.Buffer : null;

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

        using var dz = AllocateFullyWrittenOutputBuffer(backend, student.Length);
        if (!kd.TryDistillationLossBackward(
                sBuf.Buffer, tBuf.Buffer, denseBuf, idxBuf, stats, gBuf.Buffer, dz.Buffer,
                rows, cols, (float)node.Temperature, hasLabels ? (float)node.Alpha : 0f, add: false))
        {
            throw new NotSupportedException("The GPU backend declined fused full-vocabulary distillation backward.");
        }
        var grad = gpu.DeferTensorResult<T>(backend, dz.Buffer, student.Length, (int[])student._shape.Clone());
        dz.RelinquishOwnership();
        DifferentiableOps.AccumulateGrad(grads, student, grad, engine);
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
        double alpha,
        Tensor<T>? componentAccumulator)
    {
        using var __gpuOp = EnterGpuOp();
        // Sparse distillation loss stays FP32 under AutocastScope; GetOrAllocateBuffer widens FP16-tagged inputs.
        if (typeof(T) != typeof(float)
            || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || GraphMode.Current is not { } scope
            || PlacementBackend is not IKnowledgeDistillationBackend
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

        var refreshTopIdx = CaptureIndexProducers(teacherTopIndices, "SparseTopKTailDistillationLoss");
        var refreshTgtIdx = trueTargetIndices is null
            ? null
            : CaptureIndexProducers(trueTargetIndices, "SparseTopKTailDistillationLoss");
        bool hasDenseTargets = trueTargets is not null;
        var node = new GraphSparseDistillationNode(
            rows, cols, k, temperature, alpha, hasDenseTargets, teacherTopIndices, trueTargetIndices);

        var operands = hasDenseTargets && trueTargets is not null
            ? new List<Tensor<T>> { studentLogits, teacherTopProbs, trueTargets }
            : new List<Tensor<T>> { studentLogits, teacherTopProbs };
        int diffCount = operands.Count;
        DependOnIndexTensor(scope, teacherTopIndices, operands);
        DependOnIndexTensor(scope, trueTargetIndices, operands);
        var recordedInputs = operands.ToArray();

        return RecordDistillationLoss(scope, "SparseTopKTailDistillationLoss", recordedInputs, componentAccumulator, diffCount,
            (eng, output) =>
            {
                refreshTopIdx?.Invoke(eng);
                refreshTgtIdx?.Invoke(eng);
                var gpu = eng.Cast<DirectGpuTensorEngine>();
                using var __op = gpu.EnterGpuOp();
                var backend = gpu.GetBackend() ?? throw new InvalidOperationException("No GPU backend.");
                var kd = (IKnowledgeDistillationBackend)backend;

                int liveCols = recordedInputs[0]._shape[recordedInputs[0].Rank - 1];
                int liveRows = recordedInputs[0].Length / liveCols;
                int liveK = recordedInputs[1]._shape[recordedInputs[1].Rank - 1];
                node.UpdateShape(liveRows, liveCols, liveK);

                if (IsEagerHostReadable(node.TopIndices))
                    ValidateHostSparseTopIndices(node.TopIndices, liveRows, liveCols, liveK);
                if (node.TargetIndices is { } hostCheckTgt && IsEagerHostReadable(hostCheckTgt))
                    ValidateHostTargetIndices(hostCheckTgt, liveRows, liveCols);

                int componentOffset = componentAccumulator is null ? 0 : checked(KnowledgeDistillationKernelLimits.SparseRowStatsStride * liveRows);
                int requiredStatsLen = componentAccumulator is null
                    ? checked(KnowledgeDistillationKernelLimits.SparseRowStatsStride * liveRows)
                    : checked(componentOffset + KnowledgeDistillationKernelLimits.ComponentStride * liveRows);
                if (node.RowStats is null || node.RowStats.Length < requiredStatsLen || node.RowStats._gpuBuffer is null)
                {
                    node.RowStats?.Dispose();
                    node.RowStats = Tensor<float>.FromGpuBuffer(
                        backend,
                        backend.AllocateBuffer(requiredStatsLen),
                        new[] { requiredStatsLen },
                        Gpu.GpuTensorRole.Intermediate,
                        ownsBuffer: true);
                }
                var stats = node.RowStats._gpuBuffer ?? throw new InvalidOperationException("The sparse distillation loss node lost its row statistics.");

                var sContig = recordedInputs[0].IsContiguous ? recordedInputs[0] : recordedInputs[0].Contiguous();
                var qContig = recordedInputs[1].IsContiguous ? recordedInputs[1] : recordedInputs[1].Contiguous();
                var topIdxContig = node.TopIndices.IsContiguous ? node.TopIndices : node.TopIndices.Contiguous();
                var dInput = node.HasDenseTargets ? recordedInputs[2] : null;
                var dContig = dInput is null ? null : (dInput.IsContiguous ? dInput : dInput.Contiguous());
                var tgtIdxContig = node.TargetIndices is null
                    ? null
                    : (node.TargetIndices.IsContiguous ? node.TargetIndices : node.TargetIndices.Contiguous());

                bool hasLabels = alpha > 0.0 && (dContig is not null || tgtIdxContig is not null);
                using var sBuf = gpu.GetOrAllocateBuffer(backend, sContig);
                using var qBuf = gpu.GetOrAllocateBuffer(backend, qContig);
                using var topIdxBuf = gpu.GetOrAllocateInt32IndexBuffer(
                    backend, topIdxContig, originalIndices: node.TopIndices, upperBound: liveCols);
                using var denseOwned = hasLabels && dContig is not null ? gpu.GetOrAllocateBuffer(backend, dContig) : default;
                using var tgtIdxOwned = hasLabels && dContig is null && tgtIdxContig is not null
                    ? gpu.GetOrAllocateInt32IndexBuffer(backend, tgtIdxContig, originalIndices: node.TargetIndices)
                    : default;
                IGpuBuffer? denseBuf = hasLabels && dContig is not null ? denseOwned.Buffer : null;
                IGpuBuffer? tgtIdxBuf = hasLabels && dContig is null && tgtIdxContig is not null ? tgtIdxOwned.Buffer : null;

                using var loss = AllocateFullyWrittenOutputBuffer(backend, 1);
                var inlineAccumulator = gpu.PrepareInlineDistillationAccumulator(backend, componentAccumulator);
                if (!kd.TrySparseTopKDistillationLossForward(
                        sBuf.Buffer, qBuf.Buffer, topIdxBuf.Buffer, denseBuf, tgtIdxBuf, stats, loss.Buffer,
                        liveRows, liveCols, liveK, (float)temperature, hasLabels ? (float)alpha : 0f, componentOffset, inlineAccumulator))
                {
                    throw new NotSupportedException("The GPU backend declined fused sparse Top-K distillation forward.");
                }
                if (componentAccumulator is not null)
                    gpu.AccumulateDistillationComponentsGpu(backend, kd, stats, componentOffset, liveRows, componentAccumulator, inlineAccumulator);

                var tensor = gpu.DeferTensorResult<T>(backend, loss.Buffer, 1, Array.Empty<int>());
                loss.RelinquishOwnership();
                CopyResultInto(eng, tensor, output);
            },
            ExecuteSparseDistillationGpuBackwardEntry<T>,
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
        double alpha,
        Tensor<T>? componentAccumulator)
    {
        using var __gpuOp = EnterGpuOp();
        // Sparse distillation loss stays FP32 under AutocastScope; GetOrAllocateBuffer widens FP16-tagged inputs.
        if (typeof(T) != typeof(float)
            || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || GraphMode.IsActive
            || !TryGetBackend(out var backend)
            || backend is not IKnowledgeDistillationBackend kd)
        {
            return null;
        }

        var sContig = studentLogits.IsContiguous ? studentLogits : studentLogits.Contiguous();
        var qContig = teacherTopProbs.IsContiguous ? teacherTopProbs : teacherTopProbs.Contiguous();
        var topIdxContig = teacherTopIndices.IsContiguous ? teacherTopIndices : teacherTopIndices.Contiguous();
        var dContig = trueTargets is null ? null : (trueTargets.IsContiguous ? trueTargets : trueTargets.Contiguous());
        var tgtIdxContig = trueTargetIndices is null ? null : (trueTargetIndices.IsContiguous ? trueTargetIndices : trueTargetIndices.Contiguous());
        bool hasLabels = alpha > 0.0 && (dContig is not null || tgtIdxContig is not null);
        bool recording = DifferentiableOps.IsRecording<T>();

        Tensor<float>? savedStatsTensor = null;
        bool publishedSavedStats = false;
        bool accumulationStarted = false;
        Tensor<int>? snapTopIdx = null;
        Tensor<int>? snapTgtIdx = null;

        try
        {
            using var sBuf = GetOrAllocateBuffer(backend, sContig);
            using var qBuf = GetOrAllocateBuffer(backend, qContig);
            using var topIdxBuf = GetOrAllocateInt32IndexBuffer(backend, topIdxContig, originalIndices: teacherTopIndices, upperBound: cols);
            using var denseOwned = hasLabels && dContig is not null ? GetOrAllocateBuffer(backend, dContig) : default;
            using var tgtIdxOwned = hasLabels && dContig is null && tgtIdxContig is not null
                ? GetOrAllocateInt32IndexBuffer(backend, tgtIdxContig, originalIndices: trueTargetIndices)
                : default;
            IGpuBuffer? denseBuf = hasLabels && dContig is not null ? denseOwned.Buffer : null;
            IGpuBuffer? tgtIdxBuf = hasLabels && dContig is null && tgtIdxContig is not null ? tgtIdxOwned.Buffer : null;

            int componentOffset = componentAccumulator is null ? 0 : checked(KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows);
            int statsLen = componentAccumulator is null
                ? checked(KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows)
                : checked(componentOffset + KnowledgeDistillationKernelLimits.ComponentStride * rows);
            using var scratchStats = recording ? default : AllocateFullyWrittenOutputBuffer(backend, statsLen);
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
                statsBuffer = scratchStats.Buffer;
            }

            using var lossBuf = AllocateFullyWrittenOutputBuffer(backend, 1);
            if (recording)
            {
                snapTopIdx = SnapshotIndices(backend, topIdxContig);
                snapTgtIdx = tgtIdxContig is not null && hasLabels ? SnapshotIndices(backend, tgtIdxContig) : null;
            }
            var inlineAccumulator = PrepareInlineDistillationAccumulator(backend, componentAccumulator);
            accumulationStarted = inlineAccumulator is not null;
            if (!kd.TrySparseTopKDistillationLossForward(
                    sBuf.Buffer, qBuf.Buffer, topIdxBuf.Buffer, denseBuf, tgtIdxBuf, statsBuffer, lossBuf.Buffer,
                    rows, cols, k, (float)temperature, hasLabels ? (float)alpha : 0f, componentOffset, inlineAccumulator))
            {
                return null;
            }

            if (componentAccumulator is not null)
            {
                accumulationStarted = true;
                AccumulateDistillationComponentsGpu(backend, kd, statsBuffer, componentOffset, rows, componentAccumulator, inlineAccumulator);
            }

            var result = DeferTensorResult<T>(backend, lossBuf.Buffer, 1, Array.Empty<int>());
            lossBuf.RelinquishOwnership();

            if (recording)
            {
                var eagerNode = new EagerSparseDistillationNode(
                    rows, cols, k, temperature, alpha, trueTargets is not null, snapTopIdx!, snapTgtIdx)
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
                    ExecuteSparseDistillationGpuBackwardEntry<T>,
                    new object[] { eagerNode });
                publishedSavedStats = true;
            }

            return result;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException && !accumulationStarted)
        {
            if (ThrowOnGpuKernelFallback) throw;
            GpuLaunchProbe.OnFallback("TensorSparseTopKTailDistillationLoss", ex);
            return null;
        }
        finally
        {
            if (!publishedSavedStats)
            {
                snapTopIdx?.Dispose();
                snapTgtIdx?.Dispose();
                savedStatsTensor?.Dispose();
            }
        }
    }

    private static void ExecuteSparseDistillationGpuBackwardEntry<T>(
        Tensor<T> gradOutput,
        Tensor<T>[] inputs,
        Tensor<T> output,
        object[] savedState,
        IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        ExecuteSparseDistillationGpuBackward(gradOutput, inputs, engine, grads, (SparseDistillationNodeBase)savedState[0]);
    }

    private static void ExecuteSparseDistillationGpuBackward<T>(
        Tensor<T> gradOutput,
        Tensor<T>[] inputs,
        IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads,
        SparseDistillationNodeBase node)
    {
        var student = inputs[0];
        var topProbs = inputs[1];
        var denseTargets = node.HasDenseTargets && inputs.Length > 2 ? inputs[2] : null;
        var diffInputs = denseTargets is not null
            ? new[] { student, topProbs, denseTargets }
            : new[] { student, topProbs };

        if (BackwardFunctions<T>.TryCompositeBackward(
                gradOutput,
                diffInputs,
                engine,
                grads,
                e => SparseTopKTailDistillationLossDecomposed(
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

        int cols = student._shape[student.Rank - 1];
        int rows = student.Length / cols;
        int k = topProbs._shape[topProbs.Rank - 1];

        // If teacherTopProbs itself requires gradient, compute its analytical KL gradient on the device from the forward's
        // row statistics. A backend without that kernel is a loud decline: it throws under ThrowOnGpuKernelFallback and is
        // otherwise reported as a fallback before the nested tape over the decomposed graph computes it.
        if (needTopProbs && !TrySparseTeacherGradientOnDevice(gradOutput, student, topProbs, engine, grads, node, hasLabels, rows, cols, k))
        {
            const string fallbackOp = "SparseTopKTailDistillationLoss.TeacherGradient";
            if (ThrowOnGpuKernelFallback)
                throw new NotSupportedException("The GPU backend declined the sparse Top-K distillation teacher-probability gradient.");
            GpuLaunchProbe.OnFallback(fallbackOp, null);
            System.Diagnostics.Trace.TraceWarning(
                $"[DirectGpuTensorEngine.{fallbackOp}] The GPU backend has no device kernel; composing the gradient instead.");

            using var nested = new GradientTape<T>();
            var comp = SparseTopKTailDistillationLossDecomposed(
                engine, engine.StopGradient(student), topProbs, node.TopIndices,
                denseTargets is null ? null : engine.StopGradient(denseTargets),
                node.TargetIndices, node.Temperature, node.Alpha);
            var subGrads = nested.ComputeGradients(
                comp,
                new[] { topProbs },
                createGraph: false,
                seedOverride: new[] { new KeyValuePair<Tensor<T>, Tensor<T>>(comp, gradOutput) });
            if (subGrads.TryGetValue(topProbs, out var dq) && dq is not null)
                DifferentiableOps.AccumulateGrad(grads, topProbs, dq, engine);
        }

        if (hasLabels && denseTargets is not null && DifferentiableOps.IsGradientRequired(denseTargets))
        {
            int classAxis = student.Rank - 1;
            var numOps = Helpers.MathHelper.GetNumericOperations<T>();
            var negHardScale = engine.TensorMultiplyScalar(
                engine.Reshape(gradOutput, new[] { 1 }),
                numOps.FromDouble(-node.Alpha / rows));
            var ones = Enumerable.Repeat(1, student.Rank).ToArray();
            var stuHardLog = TemperatureScaledLogSoftmaxSafe(engine, student, 1.0, classAxis);
            var dTargets = engine.TensorMultiply(
                stuHardLog,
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
        var topIdxContig = node.TopIndices.IsContiguous ? node.TopIndices : node.TopIndices.Contiguous();
        var gContig = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
        var dContig = hasLabels && denseTargets is not null
            ? (denseTargets.IsContiguous ? denseTargets : denseTargets.Contiguous())
            : null;
        var iContig = hasLabels && denseTargets is null && node.TargetIndices is { } rawTgt
            ? (rawTgt.IsContiguous ? rawTgt : rawTgt.Contiguous())
            : null;

        using var sBuf = gpu.GetOrAllocateBuffer(backend, sContig);
        using var qBuf = gpu.GetOrAllocateBuffer(backend, qContig);
        using var topIdxBuf = gpu.GetOrAllocateInt32IndexBuffer(backend, topIdxContig, originalIndices: node.TopIndices, upperBound: cols);
        using var gBuf = gpu.GetOrAllocateBuffer(backend, gContig);
        using var denseOwned = dContig is not null ? gpu.GetOrAllocateBuffer(backend, dContig) : default;
        using var tgtIdxOwned = iContig is not null
            ? gpu.GetOrAllocateInt32IndexBuffer(backend, iContig, originalIndices: node.TargetIndices)
            : default;
        IGpuBuffer? denseBuf = dContig is not null ? denseOwned.Buffer : null;
        IGpuBuffer? tgtIdxBuf = iContig is not null ? tgtIdxOwned.Buffer : null;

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
                    rows, cols, k, (float)node.Temperature, hasLabels ? (float)node.Alpha : 0f, add))
            {
                throw new NotSupportedException("The GPU backend declined fused sparse Top-K distillation backward.");
            }
            into.IncrementVersion();
            gpu.BindResidentBuffer(into, target, backend);
            DifferentiableOps.CommitDirectGradWrite(grads, student, into);
            return;
        }

        using var dz = AllocateFullyWrittenOutputBuffer(backend, student.Length);
        if (!kd.TrySparseTopKDistillationLossBackward(
                sBuf.Buffer, qBuf.Buffer, topIdxBuf.Buffer, denseBuf, tgtIdxBuf, stats, gBuf.Buffer, dz.Buffer,
                rows, cols, k, (float)node.Temperature, hasLabels ? (float)node.Alpha : 0f, add: false))
        {
            throw new NotSupportedException("The GPU backend declined fused sparse Top-K distillation backward.");
        }
        var grad = gpu.DeferTensorResult<T>(backend, dz.Buffer, student.Length, (int[])student._shape.Clone());
        dz.RelinquishOwnership();
        DifferentiableOps.AccumulateGrad(grads, student, grad, engine);
    }

    /// <summary>
    /// Gradient of the sparse Top-K + tail-bucket distillation loss with respect to the teacher's Top-K probabilities,
    /// computed by the backend's device kernel from the row statistics the forward wrote. Returns false when the backend
    /// has no such kernel (or the forward's statistics are not device resident), so the caller can decline loudly.
    /// </summary>
    private static bool TrySparseTeacherGradientOnDevice<T>(
        Tensor<T> gradOutput,
        Tensor<T> student,
        Tensor<T> topProbs,
        IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads,
        SparseDistillationNodeBase node,
        bool hasLabels,
        int rows,
        int cols,
        int k)
    {
        if (engine.As<DirectGpuTensorEngine>() is not { } gpu)
            return false;
        using var __gpuOp = gpu.EnterGpuOp();
        if (gpu.GetBackend() is not { } backend
            || backend is not ISparseDistillationTeacherGradientBackend teacherKd
            || node.RowStats?._gpuBuffer is not { } stats)
        {
            return false;
        }

        var sContig = student.IsContiguous ? student : student.Contiguous();
        var qContig = topProbs.IsContiguous ? topProbs : topProbs.Contiguous();
        var topIdxContig = node.TopIndices.IsContiguous ? node.TopIndices : node.TopIndices.Contiguous();
        var gContig = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();

        using var sBuf = gpu.GetOrAllocateBuffer(backend, sContig);
        using var qBuf = gpu.GetOrAllocateBuffer(backend, qContig);
        using var topIdxBuf = gpu.GetOrAllocateInt32IndexBuffer(backend, topIdxContig, originalIndices: node.TopIndices, upperBound: cols);
        using var gBuf = gpu.GetOrAllocateBuffer(backend, gContig);
        using var dq = AllocateFullyWrittenOutputBuffer(backend, topProbs.Length);
        float softWeight = hasLabels ? (float)(1.0 - node.Alpha) : 1f;
        if (!teacherKd.TrySparseTopKDistillationTeacherGradient(
                sBuf.Buffer, qBuf.Buffer, topIdxBuf.Buffer, stats, gBuf.Buffer, dq.Buffer,
                rows, cols, k, (float)node.Temperature, softWeight, add: false))
        {
            return false;
        }

        var grad = gpu.DeferTensorResult<T>(backend, dq.Buffer, topProbs.Length, (int[])topProbs._shape.Clone());
        dq.RelinquishOwnership();
        DifferentiableOps.AccumulateGrad(grads, topProbs, grad, engine);
        return true;
    }

    // =====================================================================
    // Fused TemperatureSoftmaxTopK (GraphMode + Eager GPU)
    // =====================================================================

    /// <summary>
    /// Backward of the fused graph TemperatureSoftmaxTopK node, gathering at the indices the fused forward selected so
    /// ties route the gradient to the classes the forward returned. First order replays the differentiable
    /// decomposition under a tape. Under createGraph that replay's inner tape is not the outer one, so the gradient had
    /// no edges and a second derivative read zero: the vector-Jacobian product is instead composed from recorded ops,
    /// dL/dz = p * (G - sum_j g_j * p[idx_j]) / T with p = softmax(z / T) and G = onehot(idx)^T g.
    /// </summary>
    internal static Autodiff.BackwardFunction<T> TemperatureSoftmaxTopKBackward<T>(
        Tensor<T> logits, Tensor<int> indices, double temperature)
    {
        Tensor<T> Probabilities(IEngine eng, Tensor<T> z)
        {
            int classAxis = z.Rank - 1;
            var numOps = Helpers.MathHelper.GetNumericOperations<T>();
            var rowMax = eng.StopGradient(eng.ReduceMax(z, new[] { classAxis }, keepDims: true));
            var shifted = eng.TensorSubtract(z, eng.TensorBroadcastTo(rowMax, (int[])z._shape.Clone()));
            return eng.Softmax(eng.TensorMultiplyScalar(shifted, numOps.FromDouble(1.0 / temperature)), classAxis);
        }

        var replay = Autodiff.BackwardFunctions<T>.ReplayUnderTape(
            eng => eng.TensorTakeAlongDim(Probabilities(eng, logits), indices, logits.Rank - 1));
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            if (!Autodiff.BackwardFunctions<T>.CreatesGraph)
            {
                replay(gradOutput, inputs, output, savedState, engine, grads);
                return;
            }
            var z = inputs[0];
            if (!Autodiff.DifferentiableOps.IsGradientRequired(z)) return;
            int classAxis = z.Rank - 1;
            int vocab = z._shape[classAxis];
            var numOps = Helpers.MathHelper.GetNumericOperations<T>();
            var p = Probabilities(engine, z);
            var selected = engine.TensorTakeAlongDim(p, indices, classAxis);
            var dot = engine.ReduceSum(engine.TensorMultiply(gradOutput, selected), new[] { classAxis }, keepDims: true);
            // G[.., v] = sum_j g[.., j] * [idx[.., j] == v]: the upstream gradient scattered back onto the vocabulary.
            // TensorOneHot flattens the indices to [count, depth]: reshape it to the indices' shape plus the vocabulary.
            var oneHot = engine.Reshape(engine.TensorOneHot<T>(indices, vocab), indices._shape.Concat(new[] { vocab }).ToArray());
            var gCol = engine.Reshape(gradOutput, gradOutput._shape.Concat(new[] { 1 }).ToArray());
            var scattered = engine.ReduceSum(
                engine.TensorMultiply(oneHot, engine.TensorBroadcastTo(gCol, (int[])oneHot._shape.Clone())),
                new[] { classAxis }, keepDims: false);
            var centered = engine.TensorSubtract(scattered, engine.TensorBroadcastTo(dot, (int[])z._shape.Clone()));
            var dz = engine.TensorMultiplyScalar(engine.TensorMultiply(p, centered), numOps.FromDouble(1.0 / temperature));
            Autodiff.DifferentiableOps.AccumulateGrad(grads, z, dz, engine);
        };
    }
    private (Tensor<T> TopProbs, Tensor<int> TopIndices)? TryRecordTemperatureSoftmaxTopKGpu<T>(
        Tensor<T> logits,
        int rows,
        int cols,
        int k,
        double temperature,
        int[] outShape)
    {
        using var __gpuOp = EnterGpuOp();
        // Softmax/Top-K reductions stay FP32 under AutocastScope; GetOrAllocateBuffer widens FP16-tagged inputs.
        if (typeof(T) != typeof(float)
            || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || GraphMode.Current is not { } scope
            || PlacementBackend is not IKnowledgeDistillationBackend
            || !scope.BindEngine(this))
        {
            return null;
        }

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

                int liveCols = logits._shape[logits.Rank - 1];
                int liveRows = logits.Length / liveCols;
                int liveOutLen = checked(liveRows * k);
                var zContig = logits.IsContiguous ? logits : logits.Contiguous();

                using var inBuf = gpu.GetOrAllocateBuffer(backend, zContig);
                using var pBuf = AllocateFullyWrittenOutputBuffer(backend, liveOutLen);

                IGpuBuffer idxDest;
                if (indicesHolder._gpuBuffer is { } existingIdx
                    && ReferenceEquals(indicesHolder._gpuBackend, backend)
                    && indicesHolder._gpuBufferContainsRawInt32
                    && existingIdx.Size > 0
                    && existingIdx.SizeInBytes >= (long)liveOutLen * sizeof(int)
                    && existingIdx.Handle != inBuf.Buffer.Handle
                    && existingIdx.Handle != pBuf.Buffer.Handle)
                {
                    idxDest = existingIdx;
                }
                else
                {
                    using var freshIdx = AllocateFullyWrittenOutputBuffer(backend, liveOutLen);
                    var newIdxBuf = freshIdx.Buffer;
                    var priorOwner = indicesHolder._storage.ReplaceGpuBufferOwner(newIdxBuf);
                    freshIdx.RelinquishOwnership();
                    if (priorOwner is IGpuBuffer oldGpuBuf)
                        gpu.ReleaseAfterQueuedWork(oldGpuBuf);
                    else
                        priorOwner?.Dispose();
                    idxDest = newIdxBuf;
                }

                if (!kd.TryTemperatureSoftmaxTopK(inBuf.Buffer, pBuf.Buffer, idxDest, liveRows, liveCols, k, (float)temperature))
                    throw new NotSupportedException("The GPU backend declined fused TemperatureSoftmaxTopK.");

                indicesHolder.IncrementVersion();
                gpu.BindResidentRawInt32Buffer(indicesHolder, idxDest, backend, liveOutLen);
                var pTensor = gpu.DeferTensorResult<T>(backend, pBuf.Buffer, liveOutLen, (int[])output._shape.Clone());
                pBuf.RelinquishOwnership();
                CopyResultInto(eng, pTensor, output);
            },
            // The fused kernel has no hand-written adjoint. A null backward made the compiled plan skip the node, so
            // trainable logits silently got no gradient from TopProbs.
            TemperatureSoftmaxTopKBackward(logits, indicesHolder, temperature),
            new object[] { temperature, k });

        scope.RegisterAuxiliaryOutput(indicesHolder, probs);
        if (probs.LazySource is LazyNode<T> probsNode)
        {
            probsNode.AuxiliaryOutput = indicesHolder;
            indicesHolder.LazySource = probsNode;
        }

        return (probs, indicesHolder);
    }

    internal void BindResidentRawInt32Buffer(Tensor<int> tensor, IGpuBuffer buffer, IDirectGpuBackend backend, int elementCount)
    {
        int hostVersion = tensor.GpuCacheVersion;
        if (_residentInputBindings.TryGetValue(tensor, out var inputBinding)
            && ReferenceEquals(inputBinding.Buffer, buffer))
        {
            inputBinding.DeviceWrittenVersion = hostVersion;
        }

        tensor._gpuBuffer = buffer;
        tensor._gpuBackend = backend;
        tensor._gpuBufferVersion = hostVersion;
        tensor._gpuBufferContainsRawInt32 = true;

        var arr = tensor.GetBackingArrayForCacheLookupUnsafe();
        var capBuf = buffer;
        var capBackend = backend;
        var capCount = elementCount;
        if (arr is not null)
        {
            ReleaseSupersededActivation(arr, buffer);
            ReleaseSupersededActivation(tensor.DataVector, buffer);
            Helpers.HostSync.Remove(tensor.DataVector);
            Helpers.HostSync.Remove(arr);
            Helpers.HostSync.Register(arr, target =>
            {
                var dst = (int[])target;
                float[] raw = capBackend.DownloadBuffer(capBuf);
                int n = Math.Min(Math.Min(capCount, raw.Length), dst.Length);
                for (int i = 0; i < n; i++)
                {
#if NET5_0_OR_GREATER
                    dst[i] = BitConverter.SingleToInt32Bits(raw[i]);
#else
                    float v = raw[i];
                    dst[i] = System.Runtime.CompilerServices.Unsafe.As<float, int>(ref v);
#endif
                }
            });
        }
        else
        {
            var capturedVector = tensor.DataVector;
            Helpers.HostSync.Remove(capturedVector);
            Helpers.HostSync.Register(capturedVector, _ =>
            {
                float[] raw = capBackend.DownloadBuffer(capBuf);
                int n = Math.Min(capCount, raw.Length);
                var typedArr = new int[n];
                for (int i = 0; i < n; i++)
                {
#if NET5_0_OR_GREATER
                    typedArr[i] = BitConverter.SingleToInt32Bits(raw[i]);
#else
                    float v = raw[i];
                    typedArr[i] = System.Runtime.CompilerServices.Unsafe.As<float, int>(ref v);
#endif
                }
                capturedVector.MaterializeBacking(typedArr);
            });
        }
    }

    private (Tensor<T> TopProbs, Tensor<int> TopIndices)? TryExecuteTemperatureSoftmaxTopKEagerGpu<T>(
        Tensor<T> logits,
        int rows,
        int cols,
        int k,
        double temperature,
        int[] outShape)
    {
        using var __gpuOp = EnterGpuOp();
        // Softmax/Top-K reductions stay FP32 under AutocastScope; GetOrAllocateBuffer widens FP16-tagged inputs.
        if (typeof(T) != typeof(float)
            || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || GraphMode.IsActive
            || !TryGetBackend(out var backend)
            || backend is not IKnowledgeDistillationBackend kd)
        {
            return null;
        }

        int outLen = checked(rows * k);
        var zContig = logits.IsContiguous ? logits : logits.Contiguous();

        try
        {
            using var inBuf = GetOrAllocateBuffer(backend, zContig);
            using var pBuf = AllocateFullyWrittenOutputBuffer(backend, outLen);
            using var iBuf = AllocateFullyWrittenOutputBuffer(backend, outLen);

            if (!kd.TryTemperatureSoftmaxTopK(inBuf.Buffer, pBuf.Buffer, iBuf.Buffer, rows, cols, k, (float)temperature))
                return null;

            var topProbs = DeferTensorResult<T>(backend, pBuf.Buffer, outLen, outShape);
            pBuf.RelinquishOwnership();

            var topIndices = Tensor<int>.FromGpuBuffer(
                backend,
                iBuf.Buffer,
                (int[])outShape.Clone(),
                Gpu.GpuTensorRole.Intermediate,
                ownsBuffer: true,
                bufferContainsRawInt32: true);
            iBuf.RelinquishOwnership();
            return (topProbs, topIndices);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            if (ThrowOnGpuKernelFallback) throw;
            GpuLaunchProbe.OnFallback("TensorTemperatureSoftmaxTopK", ex);
            return null;
        }
    }
}
