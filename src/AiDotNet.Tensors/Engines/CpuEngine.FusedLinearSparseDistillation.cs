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

    private static readonly GradientTapeOptions PrivateChunkTapeOptions = new GradientTapeOptions { SuppressArenaScope = true };

    /// <summary>The gradients the chunked forward computed for a unit upstream gradient; handed out once.</summary>
    internal sealed class FusedSparseDistillationGradients<T>
    {
        public Tensor<T>? Hidden;
        public Tensor<T>? Weight;
        public Tensor<T>? Bias;
        public Tensor<T>? TeacherTopProbs;
    }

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
        if (BackwardFunctions<T>.CreatesGraph)
        {
            replay.ThrowIfMutated();
            if (BackwardFunctions<T>.TryCompositeBackward(
                    gradOutput, inputs, engine, grads, e => FusedLinearSparseDistillationComposite(e, inputs, replay)))
                return;
        }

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

        // Scaled by the upstream gradient on the engine, so a device-resident upstream is never read back.
        var g = engine.Reshape(gradOutput, new[] { 1 });
        Tensor<T> Scale(Tensor<T> grad)
        {
            using (new NoGradScope<T>())
                return engine.TensorMultiply(grad, engine.TensorBroadcastTo(g, (int[])grad._shape.Clone()));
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

        for (int start = 0; start < n; start += rowsPerChunk)
        {
            int rows = Math.Min(rowsPerChunk, n - start);
            bool whole = rows == n;
            Tensor<T> hc, qc;
            Tensor<int> ic;
            Tensor<int>? tc;
            Tensor<T> z;
            using (new NoGradScope<T>())
            {
                hc = whole ? hidden : TensorNarrow(hidden, 0, start, rows).Contiguous();
                qc = whole ? teacherTopProbs : TensorNarrow(teacherTopProbs, 0, start, rows).Contiguous();
                ic = whole ? teacherTopIndices : TensorNarrow(teacherTopIndices, 0, start, rows).Contiguous();
                tc = trueTargetIndices is null ? null
                    : whole ? trueTargetIndices : TensorNarrow(trueTargetIndices, 0, start, rows).Contiguous();
                z = TensorMatMul(hc, weight);
                // Out of place: an in-place add on a device-resident tensor would update a host copy only.
                if (bias is not null) z = TensorBroadcastAdd(z, bias);
            }

            var share = numOps.FromDouble((double)rows / n);
            Tensor<T> chunkLoss;
            if (!needGrads)
            {
                using (new NoGradScope<T>())
                    chunkLoss = TensorSparseTopKTailDistillationLoss(z, qc, ic, null, tc, temperature, alpha, componentAccumulator);
            }
            else
            {
                // A private tape differentiates the sparse loss for this chunk. It sees only tensors of its own: the
                // logits are fresh, and the teacher probabilities enter as a copy when the chunk is the caller's whole
                // tensor, so the private walk never touches the gradient slot of anything on an enclosing tape. When this
                // runs inside an enclosing backward (a recompute), that backward's no-grad suppression is lifted and its
                // thread-wide gradient tables and source filters are set aside for the private walk, then restored. The
                // private tape never manages an arena or a training step: inside an enclosing backward it sees no parent
                // and would otherwise reset the arena that the enclosing pass (and these results) live in.
                // A copy of its own, not Clone(): a copy-on-write clone puts the caller's tensor in an alias family,
                // and a later read that leases its array detaches it and advances its version, so every tape entry
                // that recorded it would see an in-place mutation that never happened.
                Tensor<T> qk = qc;
                if (whole)
                {
                    using (new NoGradScope<T>())
                    {
                        qk = new Tensor<T>((int[])qc._shape.Clone());
                        TensorCopy(qc, qk);
                    }
                }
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
                        chunkLoss = TensorSparseTopKTailDistillationLoss(z, qk, ic, null, tc, temperature, alpha, componentAccumulator);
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
                                tape.Retain(dz);
                                dProbsChunks.Add(dz);
                            }
                            else
                            {
                                var dhc = TensorMatMulTransposed(dz, weight);
                                tape.Retain(dhc);
                                dHiddenChunks.Add(dhc);
                                if (computeReadoutGrads)
                                {
                                    var dwc = TensorMatMul(TensorTranspose(hc), dz);
                                    dWeight = Accumulate(tape, dWeight, dwc);
                                    if (bias is not null)
                                        dBias = Accumulate(tape, dBias, ReduceSum(dz, new[] { 0 }, keepDims: false));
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
                total = total is null ? part : TensorAdd(total, part);
            }
        }

        var loss = total ?? throw new InvalidOperationException("FusedLinearSparseTopKTailDistillationLoss saw no rows.");
        if (!needGrads)
            return (loss, null);

        // The running sum of a readout gradient, which outlives the private tape it is computed under.
        Tensor<T> Accumulate(GradientTape<T> tape, Tensor<T>? sum, Tensor<T> chunk)
        {
            var next = sum is null ? chunk : TensorAdd(sum, chunk);
            tape.Retain(next);
            return next;
        }

        Tensor<T> Joined(List<Tensor<T>> parts)
        {
            using (new NoGradScope<T>())
                return parts.Count == 1 ? parts[0] : TensorConcatenate(parts.ToArray(), 0);
        }

        return probsGradOnly
            ? (loss, new FusedSparseDistillationGradients<T> { TeacherTopProbs = Joined(dProbsChunks) })
            : (loss, new FusedSparseDistillationGradients<T> { Hidden = Joined(dHiddenChunks), Weight = dWeight, Bias = dBias });
    }
}
