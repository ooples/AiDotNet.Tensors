using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <summary>
    /// Logit elements per row chunk of <see cref="FusedLinearSparseTopKTailDistillationLoss{T}"/>: 32M (128 MB in float).
    /// A chunk holds its logits and their gradient, so the transient is twice this. Tests lower it to force chunking.
    /// </summary>
    internal static long FusedSparseDistillationChunkElements { get; set; } = 1L << 25;

    /// <summary>Passes run for a teacher-probability gradient (tests read it to check constants get none).</summary>
    internal static int FusedSparseDistillationProbsGradPasses;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>Runs the rows in chunks. Per chunk: <c>Z = h_c·W (+ b)</c> (one GEMM, off the tape), the sparse Top-K +
    /// tail-bucket loss of <c>Z</c> through <see cref="TensorSparseTopKTailDistillationLoss{T}(Tensor{T}, Tensor{T}, Tensor{int}, Tensor{T}?, Tensor{int}?, double, double, Tensor{T}?)"/>
    /// and, while a tape records, its gradient <c>dZ</c> (that op's own fused backward, through a nested tape), then
    /// <c>dHidden_c = dZ·Wᵀ</c>, <c>dWeight += h_cᵀ·dZ</c> and <c>dBias += colsum(dZ)</c>. Every step is an engine op, so a
    /// GPU engine runs the chunks on the device with its existing GEMM and distillation kernels. The full
    /// <c>[N, vocab]</c> logits never exist.</para>
    /// <para>The loss is a mean, so the gradients are linear in the upstream scalar: they are computed in the forward and
    /// the recorded backward only scales them. A second backward over a persistent tape recomputes them chunk by chunk.
    /// With no tape recording, only the value is computed. Inside a compiled-graph capture, and for element types other
    /// than float and double, the op runs decomposed (logits on the tape, then the sparse loss), which gives the same
    /// value and gradients.</para>
    /// </remarks>
    public virtual Tensor<T> FusedLinearSparseTopKTailDistillationLoss<T>(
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
    {
        ValidateFusedLinearSparseDistillation(
            hidden, weight, bias, teacherTopProbs, teacherTopIndices, trueTargetIndices, temperature, alpha);
        // Against every original operand, before either path runs: the sparse loss downstream sees only the computed
        // logits, so an accumulator sharing the readout's storage (a bias of length DistillationLossComponents.Count)
        // would get through, and each chunk would write diagnostics into the readout the next chunk reads.
        ValidateDistillationComponentAccumulator(componentAccumulator, hidden, weight, bias, trueTargetIndices, teacherTopIndices);
        ValidateDistillationComponentAccumulator(componentAccumulator, teacherTopProbs, teacherTopProbs, null, null);
        GradientTape<T>.Current?.BindEngineIfUnset(this);

        if (GraphMode.IsActive || (typeof(T) != typeof(float) && typeof(T) != typeof(double)))
            return FusedLinearSparseDistillationDecomposed(
                hidden, weight, bias, teacherTopProbs, teacherTopIndices, trueTargetIndices, temperature, alpha,
                componentAccumulator, computeReadoutGrads);

        bool recording = DifferentiableOps.IsRecording<T>();
        // One snapshot of the ids serves the recorded loss and every replay: an int[] behind the caller's tensor can be
        // edited without bumping its version, and a replay must differentiate the loss that was computed.
        if (recording)
        {
            teacherTopIndices = FusedSparseDistillationSnapshotIndices(teacherTopIndices);
            if (trueTargetIndices is not null) trueTargetIndices = FusedSparseDistillationSnapshotIndices(trueTargetIndices);
        }
        var (loss, grads) = FusedLinearSparseDistillationChunks(
            hidden, weight, bias, teacherTopProbs, teacherTopIndices, trueTargetIndices, temperature, alpha,
            componentAccumulator, computeReadoutGrads, needGrads: recording);
        if (!recording || grads is null)
            return loss;

        // Tape inputs: hidden, then the readout (weight, bias) when it takes gradients, then the teacher probabilities.
        var tapeInputs = new List<Tensor<T>> { hidden };
        if (computeReadoutGrads)
        {
            tapeInputs.Add(weight);
            if (bias is not null) tapeInputs.Add(bias);
        }
        tapeInputs.Add(teacherTopProbs);
        DifferentiableOps.RecordIfActive<T>(
            "FusedLinearSparseTopKTailDistillationLoss", loss, tapeInputs.ToArray(),
            FusedLinearSparseDistillationBackward<T>,
            savedState: new object[]
            {
                grads,
                new FusedSparseDistillationReplay<T>(
                    hidden, weight, bias, teacherTopProbs, teacherTopIndices, trueTargetIndices, temperature, alpha,
                    computeReadoutGrads),
            });
        return loss;
    }

    private static void ValidateFusedLinearSparseDistillation<T>(
        Tensor<T> hidden, Tensor<T> weight, Tensor<T>? bias, Tensor<T> teacherTopProbs, Tensor<int> teacherTopIndices,
        Tensor<int>? trueTargetIndices, double temperature, double alpha)
    {
        if (hidden is null) throw new ArgumentNullException(nameof(hidden));
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (teacherTopProbs is null) throw new ArgumentNullException(nameof(teacherTopProbs));
        if (teacherTopIndices is null) throw new ArgumentNullException(nameof(teacherTopIndices));
        if (hidden.Rank != 2)
            throw new ArgumentException($"hidden must be rank-2 [N, d]; got rank {hidden.Rank}.", nameof(hidden));
        if (weight.Rank != 2)
            throw new ArgumentException($"weight must be rank-2 [d, vocab]; got rank {weight.Rank}.", nameof(weight));
        int n = hidden.Shape[0], d = hidden.Shape[1], vocab = weight.Shape[1];
        if (n <= 0)
            throw new ArgumentException($"hidden must have a non-empty batch (N > 0); got N={n}.", nameof(hidden));
        if (vocab <= 0)
            throw new ArgumentException($"weight must have a non-empty vocab (dim1 > 0); got vocab={vocab}.", nameof(weight));
        if (weight.Shape[0] != d)
            throw new ArgumentException($"weight dim0 ({weight.Shape[0]}) must equal hidden dim1 ({d}).", nameof(weight));
        if (bias is not null && (bias.Rank != 1 || bias.Length != vocab))
            throw new ArgumentException($"bias must be rank-1 [vocab={vocab}].", nameof(bias));
        if (teacherTopProbs.Rank != 2 || teacherTopProbs.Shape[0] != n)
            throw new ArgumentException(
                $"teacherTopProbs must be rank-2 [N={n}, K]; got [{string.Join(",", teacherTopProbs.Shape.ToArray())}].",
                nameof(teacherTopProbs));
        int k = teacherTopProbs.Shape[1];
        if (k < 1 || k > vocab)
            throw new ArgumentException($"K ({k}) must be in [1, vocab={vocab}].", nameof(teacherTopProbs));
        if (teacherTopIndices.Rank != 2 || teacherTopIndices.Shape[0] != n || teacherTopIndices.Shape[1] != k)
            throw new ArgumentException(
                $"teacherTopIndices must be [N={n}, K={k}]; got [{string.Join(",", teacherTopIndices.Shape.ToArray())}].",
                nameof(teacherTopIndices));
        if (trueTargetIndices is not null && (trueTargetIndices.Rank != 1 || trueTargetIndices.Length != n))
            throw new ArgumentException($"trueTargetIndices must be rank-1 [N={n}].", nameof(trueTargetIndices));
        if (double.IsNaN(temperature) || temperature <= 0.0 || double.IsInfinity(temperature))
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "temperature must be positive and finite.");
        if (double.IsNaN(alpha) || alpha < 0.0 || alpha > 1.0)
            throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "alpha must be in [0, 1].");
    }

    // Logits on the tape, then the sparse loss: the reference definition, used inside a graph capture and for element
    // types the chunked path does not cover. A frozen readout enters as a constant.
    private Tensor<T> FusedLinearSparseDistillationDecomposed<T>(
        Tensor<T> hidden, Tensor<T> weight, Tensor<T>? bias, Tensor<T> teacherTopProbs, Tensor<int> teacherTopIndices,
        Tensor<int>? trueTargetIndices, double temperature, double alpha, Tensor<T>? componentAccumulator,
        bool computeReadoutGrads)
    {
        var w = computeReadoutGrads ? weight : StopGradient(weight);
        var logits = TensorMatMul(hidden, w);
        if (bias is not null)
            logits = TensorAdd(logits, TensorBroadcastTo(computeReadoutGrads ? bias : StopGradient(bias), (int[])logits._shape.Clone()));
        var loss = TensorSparseTopKTailDistillationLoss(
            logits, teacherTopProbs, teacherTopIndices, null, trueTargetIndices, temperature, alpha, componentAccumulator);
        return Reshape(loss, new[] { 1 });
    }

    // The decomposed definition over the recorded inputs, for a create-graph backward: every step is a differentiable
    // engine op, so the gradients it yields stay connected to hidden, the readout and the teacher probabilities. A frozen
    // readout enters as a constant, as in the forward.
    private static Tensor<T> FusedLinearSparseDistillationComposite<T>(
        IEngine e, Tensor<T>[] inputs, FusedSparseDistillationReplay<T> replay)
    {
        var hidden = inputs[0];
        var probs = inputs[inputs.Length - 1];
        Tensor<T> weight;
        Tensor<T>? bias;
        if (replay.ComputeReadoutGrads)
        {
            weight = inputs[1];
            bias = replay.Bias is null ? null : inputs[2];
        }
        else
        {
            weight = e.StopGradient(replay.Weight);
            bias = replay.Bias is null ? null : e.StopGradient(replay.Bias);
        }

        var logits = e.TensorMatMul(hidden, weight);
        if (bias is not null)
            logits = e.TensorAdd(logits, e.TensorBroadcastTo(bias, (int[])logits._shape.Clone()));
        var loss = e.TensorSparseTopKTailDistillationLoss(
            logits, probs, replay.TeacherTopIndices, null, replay.TrueTargetIndices, replay.Temperature, replay.Alpha, null);
        return e.Reshape(loss, new[] { 1 });
    }

    /// <summary>
    /// A row block of a chunk operand. The host kernels read dense, zero-offset storage, so the block is copied here; a
    /// GPU engine returns the view itself, which its kernels read on the device.
    /// </summary>
    internal virtual Tensor<T> FusedSparseDistillationRowBlock<T>(Tensor<T> tensor, int start, int rows)
        => TensorNarrow(tensor, 0, start, rows).Contiguous();

    /// <summary>A copy of a tape entry's ids that later edits of the caller's tensor cannot reach. A GPU engine copies
    /// device-resident ids on the device.</summary>
    internal virtual Tensor<int> FusedSparseDistillationSnapshotIndices(Tensor<int> indices)
        => new Tensor<int>(indices.ToArray(), (int[])indices._shape.Clone());

    private static readonly GradientTapeOptions PrivateChunkTapeOptions = new GradientTapeOptions { SuppressArenaScope = true };

    /// <summary>The gradients the chunked forward computed for a unit upstream gradient; handed out once.</summary>
    internal sealed class FusedSparseDistillationGradients<T>
    {
        public Tensor<T>? Hidden;
        public Tensor<T>? Weight;
        public Tensor<T>? Bias;
        public Tensor<T>? TeacherTopProbs;
    }

    /// <summary>
    /// Optional backend-specialized chunk gradient accumulator for <see cref="FusedLinearSparseDistillationChunks{T}"/>
    /// that writes <c>dHidden</c> row slices in place and accumulates <c>dWeight += h_c^T * dZ</c> /
    /// <c>dBias += 1^T * dZ</c> directly without per-chunk <c>[d, vocab]</c> temporaries or final concatenation.
    /// </summary>
    internal abstract class FusedSparseDistillationChunkAccumulator<T> : IDisposable
    {
        internal abstract void AccumulateChunk(Tensor<T> dz, int start, int rows);
        internal abstract FusedSparseDistillationGradients<T> Complete();
        public abstract void Dispose();
    }

    /// <summary>
    /// Creates a backend-specialized in-place chunk gradient accumulator when available, or returns null to fall back
    /// to the generic engine-op accumulation path.
    /// </summary>
    internal virtual FusedSparseDistillationChunkAccumulator<T>? TryCreateFusedSparseDistillationChunkAccumulator<T>(
        Tensor<T> hidden, Tensor<T> weight, Tensor<T>? bias, int rowsPerChunk, bool computeReadoutGrads)
        => null;

    /// <summary>What a recomputing backward needs, and the versions that prove the inputs are still the forward's.</summary>
    internal sealed class FusedSparseDistillationReplay<T>
    {
        private readonly int[] _versions;

        internal FusedSparseDistillationReplay(
            Tensor<T> hidden, Tensor<T> weight, Tensor<T>? bias, Tensor<T> teacherTopProbs, Tensor<int> teacherTopIndices,
            Tensor<int>? trueTargetIndices, double temperature, double alpha, bool computeReadoutGrads)
        {
            Hidden = hidden;
            Weight = weight;
            Bias = bias;
            TeacherTopProbs = teacherTopProbs;
            TeacherTopIndices = teacherTopIndices;
            TrueTargetIndices = trueTargetIndices;
            Temperature = temperature;
            Alpha = alpha;
            ComputeReadoutGrads = computeReadoutGrads;
            _versions = Versions();
        }

        internal Tensor<T> Hidden { get; }
        internal Tensor<T> Weight { get; }
        internal Tensor<T>? Bias { get; }
        internal Tensor<T> TeacherTopProbs { get; }
        internal Tensor<int> TeacherTopIndices { get; }
        internal Tensor<int>? TrueTargetIndices { get; }
        internal double Temperature { get; }
        internal double Alpha { get; }
        internal bool ComputeReadoutGrads { get; }

        private int[] Versions() => new[]
        {
            Hidden.Version, Hidden.StorageMutationVersion, Weight.Version, Weight.StorageMutationVersion,
            Bias?.Version ?? 0, Bias?.StorageMutationVersion ?? 0,
            TeacherTopProbs.Version, TeacherTopProbs.StorageMutationVersion,
            TeacherTopIndices.Version, TeacherTopIndices.StorageMutationVersion,
            TrueTargetIndices?.Version ?? 0, TrueTargetIndices?.StorageMutationVersion ?? 0,
        };

        internal void ThrowIfMutated()
        {
            var now = Versions();
            for (int i = 0; i < now.Length; i++)
            {
                if (now[i] != _versions[i])
                    throw new InvalidOperationException(
                        "An input of operation 'FusedLinearSparseTopKTailDistillationLoss' was mutated in-place after being " +
                        "recorded on the gradient tape, so its gradients cannot be recomputed for a second backward.");
            }
        }
    }

    // Its own method so the composite's closure is allocated only on a create-graph pass, never on first-order ones.
    private static bool FusedLinearSparseDistillationCreateGraphBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, FusedSparseDistillationReplay<T> replay, IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        replay.ThrowIfMutated();
        return BackwardFunctions<T>.TryCompositeBackward(
            gradOutput, inputs, engine, grads, e => FusedLinearSparseDistillationComposite(e, inputs, replay));
    }

    // Backward: the forward's gradients times the upstream scalar. A second backward (a persistent tape) finds them
    // handed out and recomputes them from the recorded inputs.
    internal static void FusedLinearSparseDistillationBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var pre = (FusedSparseDistillationGradients<T>)savedState[0];
        var replay = (FusedSparseDistillationReplay<T>)savedState[1];

        // A create-graph backward differentiates the decomposed definition, so a further derivative reaches hidden and
        // the readout. The cached and recomputed gradients are values only and serve ordinary first-order passes.
        if (BackwardFunctions<T>.CreatesGraph && FusedLinearSparseDistillationCreateGraphBackward(gradOutput, inputs, replay, engine, grads))
            return;

        var dHidden = System.Threading.Interlocked.Exchange(ref pre.Hidden, null);
        var dWeight = System.Threading.Interlocked.Exchange(ref pre.Weight, null);
        var dBias = System.Threading.Interlocked.Exchange(ref pre.Bias, null);
        // The recorded order: hidden, then weight and bias when the readout takes gradients, then the teacher probs.
        int probsIndex = inputs.Length - 1;
        bool needProbs = DifferentiableOps.IsGradientRequired(inputs[probsIndex]);
        CpuEngine Recomputer()
        {
            replay.ThrowIfMutated();
            return engine.As<CpuEngine>()
                ?? throw new InvalidOperationException("FusedLinearSparseTopKTailDistillationLoss needs a CpuEngine-derived engine to recompute its gradients.");
        }

        FusedSparseDistillationGradients<T> Recompute(bool probsGradOnly)
        {
            using (new NoGradScope<T>())
            {
                var (_, again) = Recomputer().FusedLinearSparseDistillationChunks(
                    replay.Hidden, replay.Weight, replay.Bias, replay.TeacherTopProbs, replay.TeacherTopIndices,
                    replay.TrueTargetIndices, replay.Temperature, replay.Alpha, componentAccumulator: null,
                    replay.ComputeReadoutGrads, needGrads: true, probsGradOnly);
                return again ?? throw new InvalidOperationException("FusedLinearSparseTopKTailDistillationLoss could not recompute its gradients.");
            }
        }

        if (dHidden is null)
        {
            var again = Recompute(probsGradOnly: false);
            dHidden = again.Hidden;
            dWeight = again.Weight;
            dBias = again.Bias;
        }

        // Teacher probabilities are usually constants (cached targets), so their gradient is computed only when one is
        // actually required, by a pass of its own.
        Tensor<T>? dProbs = null;
        if (needProbs)
        {
            System.Threading.Interlocked.Increment(ref FusedSparseDistillationProbsGradPasses);
            dProbs = Recompute(probsGradOnly: true).TeacherTopProbs;
        }

        // Scaled by the upstream gradient. A host upstream (the usual loss seed) is read as a scalar, and a unit one
        // leaves the gradients as they are: broadcasting a host scalar against device gradients would bring them back to
        // the host. A device-resident upstream is applied on the engine, never read back.
        var numOps = MathHelper.GetNumericOperations<T>();
        bool hostUpstream = !gradOutput.IsGpuResident;
        T upstream = hostUpstream ? gradOutput.ReadFlattened().Span[0] : numOps.One;
        bool unit = hostUpstream && numOps.Equals(upstream, numOps.One);
        Tensor<T> Scale(Tensor<T> grad)
        {
            if (unit) return grad;
            using (new NoGradScope<T>())
            {
                return hostUpstream
                    ? engine.TensorMultiplyScalar(grad, upstream)
                    : engine.TensorMultiply(grad, engine.TensorBroadcastTo(
                        engine.Reshape(gradOutput, new[] { 1 }), (int[])grad._shape.Clone()));
            }
        }

        void Give(Tensor<T>? grad, int index)
        {
            if (grad is not null && index < inputs.Length && DifferentiableOps.IsGradientRequired(inputs[index]))
                DifferentiableOps.AccumulateGrad(grads, inputs[index], Scale(grad), engine);
        }

        int next = 0;
        Give(dHidden, next++);
        if (replay.ComputeReadoutGrads)
        {
            Give(dWeight, next++);
            if (replay.Bias is not null) Give(dBias, next);
        }
        Give(dProbs, probsIndex);
    }

    /// <summary>
    /// The chunked loss and, when <paramref name="needGrads"/>, the gradients for a unit upstream gradient (dWeight and
    /// dBias only when <paramref name="computeReadoutGrads"/>). Nothing is recorded on the caller's tape.
    /// </summary>
    [ScalarKernel("One scalar per row chunk (the chunk's share of the mean); the per-element work is engine ops.")]
    internal (Tensor<T> Loss, FusedSparseDistillationGradients<T>? Grads) FusedLinearSparseDistillationChunks<T>(
        Tensor<T> hidden, Tensor<T> weight, Tensor<T>? bias, Tensor<T> teacherTopProbs, Tensor<int> teacherTopIndices,
        Tensor<int>? trueTargetIndices, double temperature, double alpha, Tensor<T>? componentAccumulator,
        bool computeReadoutGrads, bool needGrads, bool probsGradOnly = false)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int n = hidden._shape[0];
        int vocab = weight._shape[1];
        long budget = Math.Max(1L, FusedSparseDistillationChunkElements);
        int rowsPerChunk = (int)Math.Max(1L, Math.Min(n, budget / vocab));
        if (rowsPerChunk >= 32 && rowsPerChunk < n) rowsPerChunk &= ~31;

        Tensor<T>? total = null;
        var dHiddenChunks = new List<Tensor<T>>();
        var dProbsChunks = new List<Tensor<T>>();
        Tensor<T>? dWeight = null;
        Tensor<T>? dBias = null;

        // On the host (float), each chunk's hidden gradient is written straight into its rows of one [n, d] result and
        // each chunk's weight gradient is accumulated by the GEMM itself (C += h_cᵀ·dz): a [d, vocab] temporary and a
        // transposed copy of the chunk per chunk, then a concatenation, made the chunked path slower than the unfused one.
        bool hostFloat = typeof(T) == typeof(float) && !SupportsGpu && !hidden.IsGpuResident && !weight.IsGpuResident;
        bool hostAccumulate = hostFloat && needGrads && !probsGradOnly;
        // The chunk logits reuse one [rowsPerChunk, vocab] buffer on the host instead of a fresh one per chunk.
        Tensor<T>? logitsBuffer = hostFloat && rowsPerChunk < n ? new Tensor<T>(new[] { rowsPerChunk, vocab }) : null;
        int width = hidden._shape[1];
        Tensor<T>? dHiddenAll = null;
        Tensor<float>? dWeightScratch = null;
        if (hostAccumulate)
        {
            dHiddenAll = new Tensor<T>(new[] { n, width });
            if (computeReadoutGrads) dWeight = new Tensor<T>(new[] { width, vocab });
        }
        using var gpuAccum = !hostAccumulate && needGrads && !probsGradOnly
            ? TryCreateFusedSparseDistillationChunkAccumulator(hidden, weight, bias, rowsPerChunk, computeReadoutGrads)
            : null;

        // Several chunks: every eager host id is checked before any chunk runs, and the chunks' diagnostics go to a private
        // delta published only when the whole forward succeeded, so a failing later chunk leaves the caller's
        // accumulator as it was (as the unfused loss, which validates every row before it writes, does).
        bool chunked = rowsPerChunk < n;
        Tensor<T>? componentDelta = null;
        if (chunked)
        {
            int k = teacherTopIndices._shape[1];
            if (IsEagerHostReadable(teacherTopIndices)) ValidateHostSparseTopIndices(teacherTopIndices, n, vocab, k);
            if (trueTargetIndices is not null && IsEagerHostReadable(trueTargetIndices))
                ValidateHostTargetIndices(trueTargetIndices, n, vocab);
            if (componentAccumulator is not null)
                componentDelta = new Tensor<T>(new[] { DistillationLossComponents.Count });
        }
        var chunkAccumulator = componentDelta ?? componentAccumulator;

        // A long counter: the last chunk's start plus the chunk size can pass int.MaxValue.
        for (long nextStart = 0; nextStart < n; nextStart += rowsPerChunk)
        {
            int start = (int)nextStart;
            int rows = Math.Min(rowsPerChunk, n - start);
            bool whole = rows == n;
            Tensor<T> hc, qc;
            Tensor<int> ic;
            Tensor<int>? tc;
            Tensor<T> qk;
            using (new NoGradScope<T>())
            {
                hc = whole ? hidden : FusedSparseDistillationRowBlock(hidden, start, rows);
                qc = whole ? teacherTopProbs : FusedSparseDistillationRowBlock(teacherTopProbs, start, rows);
                ic = whole ? teacherTopIndices : FusedSparseDistillationRowBlock(teacherTopIndices, start, rows);
                tc = trueTargetIndices is null ? null
                    : whole ? trueTargetIndices : FusedSparseDistillationRowBlock(trueTargetIndices, start, rows);
                // The probabilities enter the private tape below as an object of their own, never the caller's tensor.
                qk = whole && needGrads ? TensorNarrow(qc, 0, 0, rows) : qc;
            }

            // The chunk's temporaries (its logits, their gradient, the loss op's state) go back to the pool when the chunk
            // ends instead of waiting for a collection: on a GPU engine, device buffers held until finalization pushed every
            // step into memory-budget reclamation. What outlives the chunk is kept.
            using var chunkScope = TensorScope.Begin();
            Tensor<T> z;
            using (new NoGradScope<T>())
            {
                if (logitsBuffer is not null)
                {
                    z = rows == rowsPerChunk ? logitsBuffer : TensorNarrow(logitsBuffer, 0, 0, rows);
                    MatMulInto(z, hc, weight);
                }
                else
                {
                    z = TensorMatMul(hc, weight);
                }
                // In place on the host; out of place on a device-resident tensor, where the in-place add would
                // update a host copy only.
                if (bias is not null)
                {
                    if (z.IsGpuResident) z = TensorBroadcastAdd(z, bias);
                    else TensorBroadcastAddInPlace(z, bias);
                }
            }

            var share = numOps.FromDouble((double)rows / n);
            Tensor<T> chunkLoss;
            if (!needGrads)
            {
                using (new NoGradScope<T>())
                    chunkLoss = TensorSparseTopKTailDistillationLoss(z, qc, ic, null, tc, temperature, alpha, chunkAccumulator);
            }
            else
            {
                // A private tape differentiates the sparse loss for this chunk. It sees only tensors of its own: the
                // logits are fresh, and the teacher probabilities enter as a view of their own when the chunk is the
                // caller's whole tensor, so the private walk never touches the gradient slot of anything on an enclosing
                // tape. When this runs inside an enclosing backward (a recompute), that backward's no-grad suppression is
                // lifted and its thread-wide gradient tables and source filters are set aside for the private walk, then
                // restored. The private tape never manages an arena or a training step: inside an enclosing backward it
                // sees no parent and would otherwise reset the arena that the enclosing pass (and these results) live in.
                int savedSuppression = NoGradScope<T>.SuspendSuppression();
                var savedIndexed = DifferentiableOps._indexedGrads;
                var savedSparse = DifferentiableOps._indexedSparseGrads;
                DifferentiableOps.ClearIndexedGrads();
                DifferentiableOps.ClearIndexedSparseGrads();
                try
                {
                    using (DifferentiableOps.PushGradientRelevance<T>(null))
                    using (DifferentiableOps.PushGradientLeafSources<T>(null))
                    using (var tape = new GradientTape<T>(PrivateChunkTapeOptions))
                    {
                        chunkLoss = TensorSparseTopKTailDistillationLoss(z, qk, ic, null, tc, temperature, alpha, chunkAccumulator);
                        var seed = new Tensor<T>((int[])chunkLoss._shape.Clone());
                        seed.Fill(share);
                        var source = probsGradOnly ? qk : z;
                        var chunkGrads = tape.ComputeGradients(
                            chunkLoss, new[] { source }, createGraph: false,
                            seedOverride: new[] { new KeyValuePair<Tensor<T>, Tensor<T>>(chunkLoss, seed) });
                        var dz = chunkGrads.TryGetValue(source, out var got) && got is not null
                            ? got
                            : throw new InvalidOperationException("The sparse distillation loss produced no gradient for its input.");

                        // Consume the gradient while the private tape is alive, and retain what outlives it: on a GPU
                        // engine the tape frees the device buffers of everything created under it when it is disposed,
                        // and the joined and scaled gradients are read after that.
                        using (new NoGradScope<T>())
                        {
                            if (probsGradOnly)
                            {
                                var dpc = chunkScope.Keep(dz);
                                tape.Retain(dpc);
                                dProbsChunks.Add(dpc);
                            }
                            else if (hostAccumulate && dHiddenAll is not null)
                            {
                                AccumulateHostChunkGradients(
                                    (Tensor<float>)(object)dz, (Tensor<float>)(object)hc, (Tensor<float>)(object)weight,
                                    (Tensor<float>)(object)dHiddenAll, dWeight is null ? null : (Tensor<float>)(object)dWeight,
                                    ref dWeightScratch, start == 0, start, rows, width, vocab, this);
                                if (computeReadoutGrads && bias is not null)
                                {
                                    var dbc = ReduceSum(dz, new[] { 0 }, keepDims: false);
                                    if (dBias is null) dBias = chunkScope.Keep(dbc);
                                    else TensorAddInPlace(dBias, dbc);
                                }
                            }
                            else if (gpuAccum is not null)
                            {
                                gpuAccum.AccumulateChunk(dz, start, rows);
                            }
                            else
                            {
                                var dhc = chunkScope.Keep(TensorMatMulTransposed(dz, weight));
                                tape.Retain(dhc);
                                dHiddenChunks.Add(dhc);
                                if (computeReadoutGrads)
                                {
                                    var dwc = TensorMatMul(TensorTranspose(hc), dz);
                                    // Accumulated in place: a fresh sum per chunk held one readout-sized tensor per chunk
                                    // until collection.
                                    if (dWeight is null) { dWeight = chunkScope.Keep(dwc); tape.Retain(dWeight); }
                                    else TensorAddInPlace(dWeight, dwc);
                                    if (bias is not null)
                                    {
                                        var dbc = ReduceSum(dz, new[] { 0 }, keepDims: false);
                                        if (dBias is null) { dBias = chunkScope.Keep(dbc); tape.Retain(dBias); }
                                        else TensorAddInPlace(dBias, dbc);
                                    }
                                }
                            }
                        }
                    }
                }
                finally
                {
                    DifferentiableOps._indexedGrads = savedIndexed;
                    DifferentiableOps._indexedSparseGrads = savedSparse;
                    NoGradScope<T>.RestoreSuppression(savedSuppression);
                }
            }

            using (new NoGradScope<T>())
            {
                var part = TensorMultiplyScalar(Reshape(chunkLoss, new[] { 1 }), share);
                total = chunkScope.Keep(total is null ? part : TensorAdd(total, part));
            }
        }

        var loss = total ?? throw new InvalidOperationException("FusedLinearSparseTopKTailDistillationLoss saw no rows.");
        if (componentDelta is not null && componentAccumulator is not null)
            PublishDistillationComponentDelta(this, componentAccumulator, componentDelta);
        if (!needGrads)
            return (loss, null);

        Tensor<T> Joined(List<Tensor<T>> parts)
        {
            using (new NoGradScope<T>())
                return parts.Count == 1 ? parts[0] : TensorConcatenate(parts.ToArray(), 0);
        }

        if (gpuAccum is not null)
            return (loss, gpuAccum.Complete());

        return probsGradOnly
            ? (loss, new FusedSparseDistillationGradients<T> { TeacherTopProbs = Joined(dProbsChunks) })
            : (loss, new FusedSparseDistillationGradients<T> { Hidden = dHiddenAll ?? Joined(dHiddenChunks), Weight = dWeight, Bias = dBias });
    }

    // dH[start .. start + rows) = dz·Wᵀ, written into its rows of the result; dW = h_cᵀ·dz for the first chunk, and for
    // each later one into a reused [d, vocab] scratch that is then added in place. Both GEMMs read their operands
    // transposed in place, so no transposed copy is made.
    private static void AccumulateHostChunkGradients(
        Tensor<float> dz, Tensor<float> hc, Tensor<float> weight, Tensor<float> dHidden, Tensor<float>? dWeight,
        ref Tensor<float>? dWeightScratch, bool firstChunk, int start, int rows, int width, int vocab, CpuEngine engine)
    {
        if (!dz.IsContiguous) dz = dz.Contiguous();
        if (!hc.IsContiguous) hc = hc.Contiguous();
        if (!weight.IsContiguous) weight = weight.Contiguous();
        using var keepDz = new KeepAliveScope(dz);
        using var keepHc = new KeepAliveScope(hc);
        using var keepW = new KeepAliveScope(weight);
        using var keepDh = new KeepAliveScope(dHidden);
        var dzSpan = dz.ReadOnlyDataUnmarked.Span;
        var options = new BlasManaged.BlasOptions<float> { BetaZero = true };
        dHidden.IncrementVersion();
        BlasManaged.BlasManaged.Gemm<float>(
            dzSpan, vocab, false, weight.ReadOnlyDataUnmarked.Span, vocab, true,
            dHidden.DataUnmarked.Span.Slice(start * width, rows * width), width, rows, width, vocab, in options);
        if (dWeight is null) return;
        var target = firstChunk ? dWeight : (dWeightScratch ??= new Tensor<float>(new[] { width, vocab }));
        using (new KeepAliveScope(target))
        {
            target.IncrementVersion();
            BlasManaged.BlasManaged.Gemm<float>(
                hc.ReadOnlyDataUnmarked.Span, width, true, dzSpan, vocab, false,
                target.DataUnmarked.Span, vocab, width, vocab, rows, in options);
        }
        if (!firstChunk) engine.TensorAddInPlace(dWeight, target);
    }
}
