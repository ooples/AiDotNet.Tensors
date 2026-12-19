using System;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// GPU dispatch of the fused linear readout + sparse top-K tail distillation loss.
/// </summary>
/// <remarks>
/// <para>A composition whose compute steps are engine calls on <c>this</c>, so on a GPU engine they run as device
/// kernels: each row chunk's logits are <see cref="IEngine.TensorMatMul{T}"/> plus the bias, the loss and its logit
/// gradient are <see cref="IEngine.TensorSparseTopKTailDistillationLoss{T}(Tensor{T}, Tensor{T}, Tensor{int}, Tensor{T}?, Tensor{int}?, double, double, Tensor{T}?)"/>
/// and its backward, and the hidden, weight, and bias gradients accumulate directly into single preallocated device
/// buffers via <see cref="ITransposedAGemm"/> (<c>beta = 1</c>) and row-slice writes without per-chunk <c>[d, vocab]</c>
/// temporaries, transpose copies, or final concatenation. Only one chunk of logits exists at a time.</para>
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

    /// <summary>
    /// Preallocates single device gradient buffers and stream-ordered chunk scratch so each row chunk writes
    /// <c>dHidden</c> rows in place and accumulates <c>dWeight += h_c^T * dZ</c> and <c>dBias += 1^T * dZ</c> with
    /// <c>beta = 1</c>, avoiding per-chunk <c>[d, vocab]</c> temporaries, transpose copies, and final concatenation.
    /// </summary>
    internal override FusedSparseDistillationChunkAccumulator<T>? TryCreateFusedSparseDistillationChunkAccumulator<T>(
        Tensor<T> hidden, Tensor<T> weight, Tensor<T>? bias, int rowsPerChunk, bool computeReadoutGrads)
    {
        if (typeof(T) != typeof(float) || rowsPerChunk <= 0)
            return null;

        using var lease = EnterGpuOp();
        if (!TryGetBackend(out var backend))
            return null;
        var transposedA = backend as ITransposedAGemm;
        if (computeReadoutGrads && transposedA is null)
            return null;

        int n = hidden._shape[0];
        int d = hidden._shape[1];
        int vocab = weight._shape[1];
        if (n <= 0 || d <= 0 || vocab <= 0)
            return null;

        long nd = (long)n * d;
        long dv = (long)d * vocab;
        long cd = (long)rowsPerChunk * d;
        if (nd > int.MaxValue || (computeReadoutGrads && dv > int.MaxValue) || cd > int.MaxValue)
            return null;

        var hContig = hidden.IsContiguous ? hidden : hidden.Contiguous();
        var wContig = weight.IsContiguous ? weight : weight.Contiguous();
        return new GpuFusedSparseDistillationChunkAccumulator<T>(
            this, backend, transposedA, hContig, wContig, bias is not null, n, d, vocab, rowsPerChunk, computeReadoutGrads);
    }

    private sealed class GpuFusedSparseDistillationChunkAccumulator<T> : FusedSparseDistillationChunkAccumulator<T>
    {
        private readonly DirectGpuTensorEngine _engine;
        private readonly IDirectGpuBackend _backend;
        private readonly ITransposedAGemm? _transposedA;
        private readonly int _n;
        private readonly int _d;
        private readonly int _vocab;
        private readonly bool _computeReadoutGrads;
        private readonly bool _hasBias;

        private OwnedBuffer _hB;
        private OwnedBuffer _wB;
        private OwnedBuffer _dHidden;
        private OwnedBuffer _dWeight;
        private OwnedBuffer _dBias;
        private IGpuBuffer? _hChunk;
        private IGpuBuffer? _dhChunk;
        private IGpuBuffer? _ones;
        private bool _hasAccumulated;
        private bool _disposed;

        internal GpuFusedSparseDistillationChunkAccumulator(
            DirectGpuTensorEngine engine,
            IDirectGpuBackend backend,
            ITransposedAGemm? transposedA,
            Tensor<T> hidden,
            Tensor<T> weight,
            bool hasBias,
            int n,
            int d,
            int vocab,
            int rowsPerChunk,
            bool computeReadoutGrads)
        {
            _engine = engine;
            _backend = backend;
            _transposedA = transposedA;
            _n = n;
            _d = d;
            _vocab = vocab;
            _computeReadoutGrads = computeReadoutGrads;
            _hasBias = computeReadoutGrads && hasBias;

            try
            {
                _hB = engine.GetOrAllocateBuffer(backend, hidden);
                _wB = weight._storageOffset == 0
                    ? engine.GetWeightBufferPreferResident(backend, weight, PersistentTensorRole.Weights)
                    : engine.GetOrAllocateBuffer(backend, weight);
                _dHidden = AllocateFullyWrittenOutputBuffer(backend, checked(n * d));
                if (computeReadoutGrads)
                {
                    _dWeight = AllocateFullyWrittenOutputBuffer(backend, checked(d * vocab));
                    _hChunk = AllocateStreamOrderedScratch(backend, checked(rowsPerChunk * d));
                    if (_hasBias)
                    {
                        _dBias = AllocateFullyWrittenOutputBuffer(backend, vocab);
                        _ones = AllocateStreamOrderedScratch(backend, rowsPerChunk);
                        backend.Fill(_ones, 1f, rowsPerChunk);
                    }
                }
                _dhChunk = AllocateStreamOrderedScratch(backend, checked(rowsPerChunk * d));
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        internal override void AccumulateChunk(Tensor<T> dz, int start, int rows)
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(GpuFusedSparseDistillationChunkAccumulator<T>));
            if (_dhChunk is null)
                throw new InvalidOperationException("Chunk hidden-gradient scratch buffer is not initialized.");

            using var lease = _engine.EnterGpuOp();
            var dzContig = dz.IsContiguous ? dz : dz.Contiguous();
            using var dzB = new QueuedLease(_backend, _engine.GetOrAllocateBuffer(_backend, dzContig));
            float beta = _hasAccumulated ? 1f : 0f;

            using (_engine.EnterAutocastGemmCast("MatMul", out _))
            {
                _backend.MatMulTransposed(dzB.Buffer, _wB.Buffer, _dhChunk, rows, _d, _vocab);
                _backend.Copy(_dhChunk, 0, _dHidden.Buffer, checked(start * _d), checked(rows * _d));

                if (_computeReadoutGrads && _transposedA is not null && _hChunk is not null)
                {
                    _backend.Copy(_hB.Buffer, checked(start * _d), _hChunk, 0, checked(rows * _d));
                    _transposedA.MatMulTransposedA(_hChunk, dzB.Buffer, _dWeight.Buffer, _d, _vocab, rows, 1f, beta);
                }
            }

            if (_hasBias && _ones is not null)
            {
                using (GemmAutocastExemption.Enter())
                {
                    _backend.Gemm(_ones, dzB.Buffer, _dBias.Buffer, 1, _vocab, rows, 1f, beta);
                }
            }

            _hasAccumulated = true;
        }

        internal override FusedSparseDistillationGradients<T> Complete()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(GpuFusedSparseDistillationChunkAccumulator<T>));

            using var lease = _engine.EnterGpuOp();
            if (!_hasAccumulated)
            {
                _backend.Fill(_dHidden.Buffer, 0f, checked(_n * _d));
                if (_computeReadoutGrads)
                    _backend.Fill(_dWeight.Buffer, 0f, checked(_d * _vocab));
                if (_hasBias)
                    _backend.Fill(_dBias.Buffer, 0f, _vocab);
            }
            var gradHidden = _engine.DeferTensorResult<T>(_backend, _dHidden.Buffer, checked(_n * _d), new[] { _n, _d });
            _dHidden.RelinquishOwnership();

            Tensor<T>? gradWeight = null;
            if (_computeReadoutGrads)
            {
                gradWeight = _engine.DeferTensorResult<T>(_backend, _dWeight.Buffer, checked(_d * _vocab), new[] { _d, _vocab });
                _dWeight.RelinquishOwnership();
            }

            Tensor<T>? gradBias = null;
            if (_hasBias)
            {
                gradBias = _engine.DeferTensorResult<T>(_backend, _dBias.Buffer, _vocab, new[] { _vocab });
                _dBias.RelinquishOwnership();
            }

            return new FusedSparseDistillationGradients<T>
            {
                Hidden = gradHidden,
                Weight = gradWeight,
                Bias = gradBias,
            };
        }

        public override void Dispose()
        {
            if (_disposed)
                return;
            _disposed = true;

            if (_ones is not null)
            {
                DisposeBufferAfterQueuedUse(_backend, _ones);
                _ones = null;
            }
            if (_dhChunk is not null)
            {
                DisposeBufferAfterQueuedUse(_backend, _dhChunk);
                _dhChunk = null;
            }
            if (_hChunk is not null)
            {
                DisposeBufferAfterQueuedUse(_backend, _hChunk);
                _hChunk = null;
            }
            _dBias.DisposeAfterQueuedUse(_backend);
            _dWeight.DisposeAfterQueuedUse(_backend);
            _dHidden.DisposeAfterQueuedUse(_backend);
            _wB.DisposeAfterQueuedUse(_backend);
            _hB.DisposeAfterQueuedUse(_backend);
        }
    }
}
