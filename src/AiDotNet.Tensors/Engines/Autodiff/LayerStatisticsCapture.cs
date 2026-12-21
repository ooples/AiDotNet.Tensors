using System;
using System.Linq;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Per-step statistics of one linear map <c>Z = X·W (+ b)</c> captured during backward: a uniform row sample of
/// the layer input, of the pre-activation output and of the loss gradient with respect to the pre-activation.
/// </summary>
/// <typeparam name="T">The numeric type of tensor elements.</typeparam>
/// <remarks>
/// <para>Kronecker-factored optimizers need more than the weight gradient: they need second moments of the
/// layer input (<c>XᵀX</c>) and of the pre-activation gradient (<c>GᵀG</c>). Storing whole activations would keep
/// them alive past backward, so only <see cref="SampledRows"/> rows are gathered (an unbiased estimate of the
/// full-batch moments after scaling by <see cref="RowScale"/>).</para>
/// </remarks>
public sealed class LinearLayerStatistics<T>
{
    internal LinearLayerStatistics(Tensor<T> weight)
    {
        Weight = weight;
    }

    // Owned result buffers, one per (field, shape). A slot is never dropped while the statistics live: a captured step
    // graph writes into the slot it recorded, so a step with another row count must use another slot, not reallocate it.
    internal readonly Dictionary<(int Field, int Rows, int Cols), Tensor<T>> Slots = new();

    /// <summary>The watched weight tensor (shape <c>[in, out]</c>).</summary>
    public Tensor<T> Weight { get; }

    /// <summary>Sampled rows of the layer input, shape <c>[SampledRows, in]</c>.</summary>
    public Tensor<T>? InputRows { get; internal set; }

    /// <summary>Sampled rows of the pre-activation output, shape <c>[SampledRows, out]</c>.</summary>
    public Tensor<T>? PreActivationRows { get; internal set; }

    /// <summary>Sampled rows of dLoss/dPre-activation, shape <c>[SampledRows, out]</c>.</summary>
    public Tensor<T>? PreActivationGradientRows { get; internal set; }

    /// <summary>Full-batch <c>GᵀG</c> of the pre-activation gradient (shape <c>[out, out]</c>) when requested for this
    /// step through <see cref="LayerStatisticsCapture{T}.RequestOutputGram"/>; otherwise null.</summary>
    public Tensor<T>? OutputGradientGram { get; internal set; }

    /// <summary>Number of rows (tokens) the layer processed this step.</summary>
    public int TotalRows { get; internal set; }

    /// <summary>Number of sampled rows.</summary>
    public int SampledRows { get; internal set; }

    /// <summary><see cref="TotalRows"/> / <see cref="SampledRows"/>: scales sampled moments to full-batch moments.</summary>
    public double RowScale => SampledRows == 0 ? 0.0 : (double)TotalRows / SampledRows;

    /// <summary>How many linear ops used the weight on <see cref="Step"/>. Above 1 (a tied or recurrent weight) the row
    /// tensors hold the last use only and do not describe the whole gradient.</summary>
    public int CaptureCount { get; internal set; }

    /// <summary>The activation applied to this layer's pre-activation, fused into its op or as the next op when that
    /// op's output feeds another watched layer (<see cref="FusedActivationType.None"/> for a plain linear map).</summary>
    public FusedActivationType Activation { get; internal set; }

    /// <summary>Sampled rows of the activation derivative at the pre-activation, shape <c>[SampledRows, out]</c>; null for
    /// <see cref="FusedActivationType.None"/> (derivative 1) or an activation without a closed-form derivative here.</summary>
    public Tensor<T>? ActivationDerivativeRows { get; internal set; }

    /// <summary>The watched weight of the layer whose op output is exactly this layer's input on this step (for example the
    /// first projection of a two-layer MLP block), or null. Rows of both layers share one sample index, so cross moments
    /// <c>X_belowᵀ X_this</c> are consistent.</summary>
    public Tensor<T>? Feeder { get; internal set; }

    /// <summary>The step (see <see cref="LayerStatisticsCapture{T}.StepIndex"/>) these statistics belong to.</summary>
    public long Step { get; internal set; } = -1;
}

/// <summary>
/// Opt-in capture of per-layer statistics for Kronecker-factored optimizers. Watch the weights of the linear maps
/// you need, call <see cref="BeginStep"/> before each forward pass, run forward and backward on any tape path
/// (eager, compiled or graph-replayed), then read <see cref="Statistics"/>.
/// </summary>
/// <typeparam name="T">The numeric type of tensor elements.</typeparam>
/// <remarks>
/// <para>Capture happens inside the backward functions of the linear op family (<c>TensorMatMul</c> with a watched
/// right operand, <c>FusedLinear</c> with or without a fused activation, and the fused linear cross-entropy readout),
/// so every backward walker sees it. Nothing is recorded when no weight is watched: the hook is a single static
/// counter check.</para>
/// </remarks>
public sealed class LayerStatisticsCapture<T> : IDisposable
{
    private static readonly ConditionalWeakTable<Tensor<T>, LayerStatisticsCapture<T>> s_owner = new();
    private static int s_watchedCount;

    private readonly Dictionary<Tensor<T>, LinearLayerStatistics<T>> _stats = new(ReferenceEqualityComparer<Tensor<T>>.Instance);
    private readonly HashSet<Tensor<T>> _gramRequested = new(ReferenceEqualityComparer<Tensor<T>>.Instance);
    private readonly Dictionary<int, Tensor<int>> _rowIndex = new();
    private readonly Dictionary<BufferKey, Tensor<T>> _outputOwner = new();
    // Every watched weight that read a buffer as its input: one lower output can feed several upper layers.
    private readonly Dictionary<BufferKey, List<Tensor<T>>> _inputOwner = new();
    // Every activation op applied to a buffer this step (one output can feed several activation branches).
    private readonly Dictionary<BufferKey, List<(BufferKey Output, FusedActivationType Kind)>> _activationOf = new();
    private readonly Dictionary<BufferKey, BufferKey> _alias = new();
    private static readonly List<WeakReference<LayerStatisticsCapture<T>>> s_live = new();
    private readonly Random _rng;
    private readonly object _gate = new();
    private bool _disposed;

    /// <summary>Creates a capture that samples <paramref name="sampledRows"/> rows per layer and step.</summary>
    /// <param name="sampledRows">Rows sampled per layer and step (clamped to the rows available).</param>
    /// <param name="seed">Seed of the row sampler.</param>
    public LayerStatisticsCapture(int sampledRows, int seed)
    {
        if (sampledRows < 1) throw new ArgumentOutOfRangeException(nameof(sampledRows), "Must be at least 1.");
        SampledRowsPerLayer = sampledRows;
        _rng = new Random(seed);
    }

    /// <summary>
    /// Creates a capture that samples a fraction of each layer's rows per step: <c>max(minimumRows, round(fraction * rows))</c>,
    /// clamped to the rows available.
    /// </summary>
    /// <param name="sampleFraction">Fraction of rows sampled, in (0, 1].</param>
    /// <param name="minimumRows">Lower bound on the rows sampled.</param>
    /// <param name="seed">Seed of the row sampler.</param>
    public LayerStatisticsCapture(double sampleFraction, int minimumRows, int seed)
    {
        if (double.IsNaN(sampleFraction) || sampleFraction <= 0.0 || sampleFraction > 1.0)
            throw new ArgumentOutOfRangeException(nameof(sampleFraction), "Must be in (0, 1].");
        if (minimumRows < 1) throw new ArgumentOutOfRangeException(nameof(minimumRows), "Must be at least 1.");
        SampleFraction = sampleFraction;
        SampledRowsPerLayer = minimumRows;
        _rng = new Random(seed);
    }

    /// <summary>Rows sampled per layer and step (the minimum when <see cref="SampleFraction"/> is set).</summary>
    public int SampledRowsPerLayer { get; }

    /// <summary>Fraction of rows sampled per layer and step, or null for a fixed row count.</summary>
    public double? SampleFraction { get; }

    /// <summary>Index of the current step (incremented by <see cref="BeginStep"/>).</summary>
    public long StepIndex { get; private set; } = -1;

    /// <summary>Statistics captured so far, keyed by watched weight.</summary>
    public IReadOnlyDictionary<Tensor<T>, LinearLayerStatistics<T>> Statistics => _stats;

    /// <summary>Starts capturing statistics for the linear map whose weight is <paramref name="weight"/>.</summary>
    /// <exception cref="InvalidOperationException">Another capture already watches <paramref name="weight"/>.</exception>
    public void Watch(Tensor<T> weight)
    {
        if (!TryWatch(weight))
            throw new InvalidOperationException("The weight is already watched by another LayerStatisticsCapture.");
    }

    /// <summary>
    /// Starts capturing statistics for <paramref name="weight"/> unless another capture already watches it.
    /// </summary>
    /// <returns>True when this capture watches the weight (already or now); false when another capture owns it.</returns>
    public bool TryWatch(Tensor<T> weight)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        lock (_gate)
        {
            // A disposed capture never releases a registration made afterwards: reject it before touching global state.
            if (_disposed) throw new ObjectDisposedException(nameof(LayerStatisticsCapture<T>));
            if (_stats.ContainsKey(weight)) return true;
            if (s_owner.TryGetValue(weight, out var other) && !ReferenceEquals(other, this))
                return false;
            s_owner.Remove(weight);
            s_owner.Add(weight, this);
            if (_stats.Count == 0)
                lock (s_live) s_live.Add(new WeakReference<LayerStatisticsCapture<T>>(this));
            _stats[weight] = new LinearLayerStatistics<T>(weight);
            Interlocked.Increment(ref s_watchedCount);
            return true;
        }
    }

    /// <summary>Requests the full-batch <c>GᵀG</c> for <paramref name="weight"/> on the current step only.</summary>
    public void RequestOutputGram(Tensor<T> weight)
    {
        lock (_gate) _gramRequested.Add(weight);
    }

    /// <summary>Begins a new step: draws fresh row samples (written in place, so replayed graphs see them).</summary>
    public void BeginStep()
    {
        lock (_gate)
        {
            StepIndex++;
            _outputOwner.Clear();
            _inputOwner.Clear();
            _activationOf.Clear();
            _alias.Clear();
            foreach (var kv in _rowIndex)
                Resample(kv.Key, kv.Value);
        }
    }

    /// <summary>Clears the per-step <see cref="RequestOutputGram"/> requests (call after the optimizer step).</summary>
    public void EndStep()
    {
        lock (_gate)
        {
            _gramRequested.Clear();
            _outputOwner.Clear(); // release the activation buffers the pairing keys reference
            _inputOwner.Clear();
            _activationOf.Clear();
            _alias.Clear();
        }
    }

    private void Resample(int totalRows, Tensor<int> index)
    {
        int k = index.Length;
        // partial Fisher-Yates over [0, totalRows): k distinct rows, uniform, bit-identical with zero heap allocs
        var dst = index.AsWritableSpan();
        int[] pool = System.Buffers.ArrayPool<int>.Shared.Rent(totalRows);
        try
        {
            for (int i = 0; i < totalRows; i++) pool[i] = i;
            for (int i = 0; i < k; i++)
            {
                int j = i + _rng.Next(totalRows - i);
                int chosen = pool[j];
                pool[j] = pool[i];
                dst[i] = chosen;
            }
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(pool);
        }
        index.MarkModified(); // host write: invalidate any device copy so replays read the new sample
    }

    private Tensor<int> RowIndexFor(int totalRows)
    {
        if (!_rowIndex.TryGetValue(totalRows, out var idx))
        {
            int k = SampleFraction is double f
                ? Math.Max(SampledRowsPerLayer, (int)Math.Round(f * totalRows))
                : SampledRowsPerLayer;
            k = Math.Min(k, totalRows);
            idx = new Tensor<int>(new[] { k });
            Resample(totalRows, idx);
            _rowIndex[totalRows] = idx;
        }
        return idx;
    }

    /// <summary>Backward hook of the linear op family. No-op unless <paramref name="weight"/> is watched.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void OnLinearBackward(Tensor<T> weight, Tensor<T> input, Tensor<T>? preActivation,
        Tensor<T> preActivationGradient, IEngine engine, Tensor<T>? bias = null, Tensor<T>? output = null,
        FusedActivationType activation = FusedActivationType.None)
    {
        if (Volatile.Read(ref s_watchedCount) == 0) return;
        if (!s_owner.TryGetValue(weight, out var capture)) return;
        capture.Capture(weight, input, preActivation, preActivationGradient, engine, bias, output, activation);
    }

    /// <summary>
    /// The linear hook for a backward that has only the gradient AFTER the layer's fused activation (a compiled plan's
    /// specialized backward, which applies the activation derivative inside its kernel): the pre-activation and its
    /// derivative are recomputed on the sampled rows only, so the full-size masked gradient is never formed.
    /// </summary>
    internal static void OnLinearBackwardAfterActivation(Tensor<T> weight, Tensor<T> input, Tensor<T> outputGradient,
        IEngine engine, Tensor<T>? bias, Tensor<T> output, FusedActivationType activation)
    {
        if (Volatile.Read(ref s_watchedCount) == 0) return;
        if (!s_owner.TryGetValue(weight, out var capture)) return;
        capture.Capture(weight, input, null, outputGradient, engine, bias, output, activation, gradientIsAfterActivation: true);
    }

    /// <summary>Whether <see cref="OnLinearBackwardAfterActivation"/> can apply <paramref name="activation"/>'s
    /// derivative (default parameters only).</summary>
    internal static bool DerivesAfterActivation(FusedActivationType activation)
        => activation is FusedActivationType.None or FusedActivationType.ReLU or FusedActivationType.Sigmoid
            or FusedActivationType.Tanh or FusedActivationType.GELU or FusedActivationType.Swish;

    /// <summary>
    /// Backward hook of the standalone elementwise activations: remembers that <paramref name="output"/> is
    /// <paramref name="kind"/> applied to <paramref name="input"/>, so a linear layer whose input is that output can be
    /// paired with the linear layer that produced the activation's input (a layer followed by its own activation op).
    /// </summary>
    internal static void OnActivationBackward(Tensor<T> input, Tensor<T> output, FusedActivationType kind)
    {
        if (Volatile.Read(ref s_watchedCount) == 0) return;
        foreach (var c in Live())
            lock (c._gate)
            {
                var outKey = c.Canonical(BufferKey.Of(output));
                if (!input.IsContiguous || !output.IsContiguous || !c._inputOwner.ContainsKey(outKey)) continue;
                var inKey = c.Canonical(BufferKey.Of(input));
                if (!c._activationOf.TryGetValue(inKey, out var links)) c._activationOf[inKey] = links = new();
                if (!links.Contains((outKey, kind))) links.Add((outKey, kind));
            }
    }

    /// <summary>
    /// Declares that <paramref name="copy"/> holds the values of <paramref name="original"/> on this step (a detached
    /// segment input or a recomputed segment output under gradient checkpointing), so layers on either side of the copy
    /// are still paired through <see cref="LinearLayerStatistics{T}.Feeder"/>. No-op when nothing is watched.
    /// </summary>
    /// <param name="copy">The tensor that holds a copy of the values.</param>
    /// <param name="original">The tensor whose values it copies.</param>
    public static void RegisterAlias(Tensor<T> copy, Tensor<T> original)
    {
        if (Volatile.Read(ref s_watchedCount) == 0 || copy is null || original is null || ReferenceEquals(copy, original)) return;
        foreach (var c in Live())
            lock (c._gate)
            {
                var from = BufferKey.Of(copy);
                var to = c.Canonical(BufferKey.Of(original));
                if (!from.Equals(to)) c._alias[from] = to;
            }
    }

    private static List<LayerStatisticsCapture<T>> Live()
    {
        var live = new List<LayerStatisticsCapture<T>>();
        lock (s_live)
        {
            s_live.RemoveAll(w => !w.TryGetTarget(out var c) || c._disposed);
            // A target can still be collected after RemoveAll, so each one is resolved again here.
            live.AddRange(s_live
                .Select(w => w.TryGetTarget(out var c) ? c : null)
                .Where(c => c is not null)
                .Select(c => c!));
        }
        return live;
    }

    // Follows alias links to the buffer the values were first produced in (bounded: links only point to older keys).
    private BufferKey Canonical(BufferKey key)
    {
        for (int hop = 0; hop < 64 && _alias.TryGetValue(key, out var next); hop++) key = next;
        return key;
    }

    /// <summary>True when <paramref name="weight"/> is watched by some capture (cheap; for paths that must
    /// materialize the pre-activation gradient only when it is needed).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool IsWatched(Tensor<T> weight)
        => Volatile.Read(ref s_watchedCount) != 0 && s_owner.TryGetValue(weight, out _);

    /// <summary>Whether a live capture watches any of <paramref name="parameters"/>: a training plan compiled now must
    /// keep the backward functions that report to it.</summary>
    internal static bool WatchesAny(IEnumerable<Tensor<T>> parameters)
    {
        if (Volatile.Read(ref s_watchedCount) == 0) return false;
        foreach (var parameter in parameters)
            if (s_owner.TryGetValue(parameter, out _)) return true;
        return false;
    }

    private void Capture(Tensor<T> weight, Tensor<T> input, Tensor<T>? pre, Tensor<T> grad, IEngine engine, Tensor<T>? bias,
        Tensor<T>? output, FusedActivationType activation, bool gradientIsAfterActivation = false)
    {
        if (_disposed || weight.Rank != 2) return;
        // Only the op's own fused activation turns a gradient after it into dL/dZ; one paired from a separate activation op
        // below already had its derivative applied by that op's backward.
        bool applyDerivative = gradientIsAfterActivation && activation != FusedActivationType.None;
        int inF = weight._shape[0], outF = weight._shape[1];
        // A zero-width layer has no rows to sample (and the row count below would divide by zero).
        if (inF == 0 || outF == 0) return;
        if (input.Length % inF != 0 || grad.Length % outF != 0) return;
        int rows = input.Length / inF;
        if (grad.Length / outF != rows || (pre is not null && pre.Length / outF != rows)) return;
        LinearLayerStatistics<T> st;
        Tensor<int> idx;
        bool gram;
        lock (_gate)
        {
            st = _stats[weight];
            idx = RowIndexFor(rows);
            gram = _gramRequested.Contains(weight);
            st.Feeder = null;
            // Pair layers whose input is the (activated) output of another watched layer's op on this step. Backward
            // visits the upper layer first, so the link is made from whichever side is captured second.
            // Only row-major buffers pair: a strided view of the same storage (a transpose) does not keep row identity,
            // so its sampled rows would not line up with the other layer's.
            if (input.IsContiguous)
            {
                var inKey = Canonical(BufferKey.Of(input));
                if (_outputOwner.TryGetValue(inKey, out var below) && below._shape[1] == inF) st.Feeder = below;
                if (!_inputOwner.TryGetValue(inKey, out var readers)) _inputOwner[inKey] = readers = new List<Tensor<T>>();
                if (!readers.Contains(weight)) readers.Add(weight);
            }
            if (output is not null && output.IsContiguous)
            {
                var outKey = Canonical(BufferKey.Of(output));
                _outputOwner[outKey] = weight;
                SetFeeder(outKey, weight);
                // Linear op followed by its own activation op: the layers above read the activation's output.
                if (activation == FusedActivationType.None && _activationOf.TryGetValue(outKey, out var links))
                {
                    // Every branch's layer is fed by this one; the layer's activation is known only when they agree.
                    var fedKinds = links.Where(link => SetFeeder(link.Output, weight)).Select(link => link.Kind).ToList();
                    if (fedKinds.Count > 0 && fedKinds.All(kind => kind == fedKinds[0])) activation = fedKinds[0];
                }
            }
        }
        using (new NoGradScope<T>())
        {
            var x2 = engine.Reshape(input.IsContiguous ? input : input.Contiguous(), new[] { rows, inF });
            var g2 = engine.Reshape(grad.IsContiguous ? grad : grad.Contiguous(), new[] { rows, outF });
            var xs = engine.TensorIndexSelect(x2, idx, 0);
            st.InputRows = Store(st, SlotInput, xs, engine);
            if (pre is not null)
            {
                var z2 = engine.Reshape(pre.IsContiguous ? pre : pre.Contiguous(), new[] { rows, outF });
                st.PreActivationRows = Store(st, SlotPre, engine.TensorIndexSelect(z2, idx, 0), engine);
            }
            else
            {
                // pre-activation not kept by this op: recompute only the sampled rows, Xs·W (+ b)
                var zs = engine.TensorMatMul(xs, weight);
                // Broadcast explicitly: a strict shape policy rejects [sample, out] + [out].
                st.PreActivationRows = Store(st, SlotPre,
                    bias is null ? zs : engine.TensorAdd(zs, engine.TensorBroadcastTo(FeatureBias(bias, outF, engine), (int[])zs._shape.Clone())), engine);
            }
            st.Activation = activation;
            var dz = ActivationDerivative(st.PreActivationRows, activation, engine);
            var gs = engine.TensorIndexSelect(g2, idx, 0);
            // dL/dZ on the sampled rows: the activation derivative times the gradient after the activation.
            if (applyDerivative && dz is not null) gs = engine.TensorMultiply(gs, dz);
            st.PreActivationGradientRows = Store(st, SlotGradient, gs, engine);
            st.ActivationDerivativeRows = dz is null ? null : Store(st, SlotDerivative, dz, engine);
            if (gram)
            {
                // The Gram is of dL/dZ over every row: a gradient taken after the op's own activation is first multiplied
                // by the activation derivative of the full pre-activation (recomputed when the op did not keep it).
                var gz = g2;
                if (applyDerivative)
                {
                    Tensor<T> zFull = pre is not null
                        ? engine.Reshape(pre.IsContiguous ? pre : pre.Contiguous(), new[] { rows, outF })
                        : engine.TensorMatMul(x2, weight);
                    if (pre is null && bias is not null)
                        zFull = engine.TensorAdd(zFull, engine.TensorBroadcastTo(FeatureBias(bias, outF, engine), new[] { rows, outF }));
                    if (ActivationDerivative(zFull, activation, engine) is { } dzFull) gz = engine.TensorMultiply(g2, dzFull);
                }
                st.OutputGradientGram = Store(st, SlotGram, engine.TensorMatMul(engine.TensorTranspose(gz), gz), engine);
            }
            else
            {
                st.OutputGradientGram = null;
            }
        }
        st.CaptureCount = st.Step == StepIndex ? st.CaptureCount + 1 : 1;
        st.TotalRows = rows;
        st.SampledRows = idx.Length;
        st.Step = StepIndex;
    }

    // A bias over the output features alone ([outF], or [1, 1, outF] for a rank-3 input) as [outF]: the sampled rows are
    // rank 2, so a rank-3 bias would not broadcast to them.
    private static Tensor<T> FeatureBias(Tensor<T> bias, int outF, IEngine engine)
        => bias.Rank > 1 && bias.Length == outF ? engine.Reshape(bias.IsContiguous ? bias : bias.Contiguous(), new[] { outF }) : bias;

    // Marks every watched layer that read <paramref name="key"/> as fed by <paramref name="weight"/>. Caller holds _gate.
    private bool SetFeeder(BufferKey key, Tensor<T> weight)
    {
        if (!_inputOwner.TryGetValue(key, out var readers)) return false;
        bool any = false;
        // Rows line up only when the upper layer reads exactly the lower layer's output width.
        var fed = readers
            .Where(above => above._shape[0] == weight._shape[1])
            .Select(above => _stats.TryGetValue(above, out var aboveSt) ? aboveSt : null)
            .Where(aboveSt => aboveSt is not null);
        foreach (var aboveSt in fed)
        {
            aboveSt!.Feeder = weight;
            any = true;
        }
        return any;
    }

    // Captured statistics are read by the optimizer after backward, but the gathers above are backward temporaries
    // whose pooled buffers are recycled within the same backward pass. Copy them into buffers the capture owns,
    // allocated outside any arena or scope and reused across steps (stable addresses for replayed graphs).
    private const int SlotInput = 0, SlotPre = 1, SlotGradient = 2, SlotDerivative = 3, SlotGram = 4;

    private static Tensor<T> Store(LinearLayerStatistics<T> st, int field, Tensor<T> src, IEngine engine)
    {
        var key = (field, src.Rank > 0 ? src._shape[0] : 1, src.Rank > 1 ? src._shape[1] : 1);
        if (!st.Slots.TryGetValue(key, out var slot) || !slot._shape.AsSpan().SequenceEqual(src._shape))
        {
            using (TensorArena.Suspend())
            using (TensorScope.Suspend())
                slot = new Tensor<T>((int[])src._shape.Clone());
            st.Slots[key] = slot;
        }
        // Outside a compiled plan's action scratch: a scratch slot is handed to the same op position on the next step,
        // so a statistics buffer leased from it was overwritten before the optimizer read it. The slot's own device
        // buffer is made on the first (uncaptured) step and written in place from then on, also under graph capture.
        var previousPool = DirectGpuTensorEngine.EnterScratchPool(null);
        try
        {
            engine.TensorCopy(src, slot);
        }
        finally
        {
            DirectGpuTensorEngine.RestoreScratchPool(previousPool);
        }
        return slot;
    }

    private static Tensor<T>? ActivationDerivative(Tensor<T>? z, FusedActivationType activation, IEngine engine)
    {
        if (z is null || activation == FusedActivationType.None) return null;
        var ones = engine.TensorAddScalar(engine.TensorMultiplyScalar(z, MathHelper.GetNumericOperations<T>().Zero),
            MathHelper.GetNumericOperations<T>().One);
        switch (activation)
        {
            case FusedActivationType.ReLU: return engine.ReluBackward(ones, z);
            case FusedActivationType.Sigmoid: return engine.SigmoidBackward(ones, engine.Sigmoid(z));
            case FusedActivationType.Tanh: return engine.TanhBackward(ones, engine.Tanh(z));
            case FusedActivationType.GELU: return engine.GeluBackward(ones, z);
            case FusedActivationType.Swish: return engine.SwishBackward(ones, z);
            default: return null;
        }
    }

    /// <summary>Identity of the buffer a tensor reads (views of one buffer compare equal).</summary>
    private readonly struct BufferKey : IEquatable<BufferKey>
    {
        private readonly object _storage;
        private readonly int _offset, _length;
        private BufferKey(object storage, int offset, int length) { _storage = storage; _offset = offset; _length = length; }
        internal static BufferKey Of(Tensor<T> t) => new(t.StorageIdentity, t._storageOffset, t.Length);
        public bool Equals(BufferKey o) => ReferenceEquals(_storage, o._storage) && _offset == o._offset && _length == o._length;
        public override bool Equals(object? obj) => obj is BufferKey o && Equals(o);
        public override int GetHashCode() => RuntimeHelpers.GetHashCode(_storage) * 31 + _offset * 7 + _length;
    }

    /// <summary>
    /// What one step's backward recorded for the watched weights of a step graph: a replay of the graph writes the same
    /// buffers and leaves the host-side bookkeeping (<see cref="LinearLayerStatistics{T}.Step"/>, pairing, counts) to
    /// <see cref="ApplyReplay"/>.
    /// </summary>
    internal sealed class StepRecord
    {
        internal StepRecord(Entry[] entries, LayerStatisticsCapture<T>?[] owners) { Entries = entries; Owners = owners; }
        internal Entry[] Entries { get; }

        /// <summary>The capture that watched each of the step's parameters when it was recorded (null: unwatched).</summary>
        internal LayerStatisticsCapture<T>?[] Owners { get; }

        /// <summary>Every buffer the recorded step writes (a replay leaves their host copies stale).</summary>
        internal IEnumerable<Tensor<T>> Buffers
        {
            get
            {
                foreach (var e in Entries)
                    foreach (var t in new[] { e.InputRows, e.PreActivationRows, e.PreActivationGradientRows,
                                 e.ActivationDerivativeRows, e.OutputGradientGram }.Where(t => t is not null))
                        yield return t!;
            }
        }

        internal readonly struct Entry
        {
            internal Entry(LayerStatisticsCapture<T> capture, LinearLayerStatistics<T> stats)
            {
                Capture = capture;
                Stats = stats;
                CaptureCount = stats.CaptureCount;
                Feeder = stats.Feeder;
                Activation = stats.Activation;
                TotalRows = stats.TotalRows;
                SampledRows = stats.SampledRows;
                InputRows = stats.InputRows;
                PreActivationRows = stats.PreActivationRows;
                PreActivationGradientRows = stats.PreActivationGradientRows;
                ActivationDerivativeRows = stats.ActivationDerivativeRows;
                OutputGradientGram = stats.OutputGradientGram;
            }
            internal LayerStatisticsCapture<T> Capture { get; }
            internal LinearLayerStatistics<T> Stats { get; }
            internal int CaptureCount { get; }
            internal Tensor<T>? Feeder { get; }
            internal FusedActivationType Activation { get; }
            internal int TotalRows { get; }
            internal int SampledRows { get; }
            internal Tensor<T>? InputRows { get; }
            internal Tensor<T>? PreActivationRows { get; }
            internal Tensor<T>? PreActivationGradientRows { get; }
            internal Tensor<T>? ActivationDerivativeRows { get; }
            internal Tensor<T>? OutputGradientGram { get; }
        }
    }

    /// <summary>How a recorded step graph matches the current step's output Gram requests.</summary>
    internal enum ReplayFit
    {
        /// <summary>The graph computes exactly the Grams requested now.</summary>
        Exact,
        /// <summary>A Gram is requested that the graph does not compute: run this step without the graph.</summary>
        MissingGram,
        /// <summary>The graph computes a Gram no longer requested: record the graph again.</summary>
        ExtraGram,
        /// <summary>
        /// Which capture watches the parameters changed since the graph was recorded (a capture disposed, another one
        /// watching, a weight newly watched): the graph's statistics would go to the wrong capture or none, so record it
        /// again.
        /// </summary>
        WatchesChanged,
    }

    /// <summary>
    /// Forgets what the current step captured for <paramref name="parameters"/>, before the step's body runs again within
    /// the same step (a graph capture after its pre-pass): the second run replaces the first instead of counting as a
    /// second use of each weight.
    /// </summary>
    internal static void RewindStep(IReadOnlyList<Tensor<T>> parameters)
    {
        if (Volatile.Read(ref s_watchedCount) == 0) return;
        foreach (var parameter in parameters)
        {
            if (!s_owner.TryGetValue(parameter, out var capture)) continue;
            lock (capture._gate)
                if (capture._stats.TryGetValue(parameter, out var st) && st.Step == capture.StepIndex) st.CaptureCount = 0;
        }
    }

    /// <summary>What the step just run recorded for <paramref name="parameters"/>, or null when nothing is watched.</summary>
    internal static StepRecord? RecordStep(IReadOnlyList<Tensor<T>> parameters)
    {
        if (Volatile.Read(ref s_watchedCount) == 0) return null;
        var entries = new List<StepRecord.Entry>();
        var owners = new LayerStatisticsCapture<T>?[parameters.Count];
        bool anyWatched = false;
        for (int i = 0; i < parameters.Count; i++)
        {
            if (!s_owner.TryGetValue(parameters[i], out var capture)) continue;
            owners[i] = capture;
            anyWatched = true;
            lock (capture._gate)
                if (capture._stats.TryGetValue(parameters[i], out var st) && st.Step == capture.StepIndex)
                    entries.Add(new StepRecord.Entry(capture, st));
        }
        return anyWatched ? new StepRecord(entries.ToArray(), owners) : null;
    }

    /// <summary>
    /// Whether a graph recorded as <paramref name="record"/> (null: it recorded no statistics) over
    /// <paramref name="parameters"/> still reports to the captures watching them now, and computes the output Grams
    /// requested on this step.
    /// </summary>
    internal static ReplayFit FitReplay(StepRecord? record, IReadOnlyList<Tensor<T>> parameters)
    {
        if (record is null)
        {
            if (Volatile.Read(ref s_watchedCount) == 0) return ReplayFit.Exact;
            foreach (var parameter in parameters)
                if (s_owner.TryGetValue(parameter, out _)) return ReplayFit.WatchesChanged;
            return ReplayFit.Exact;
        }
        // Each parameter must still be watched by the capture (or none) that watched it when the graph was recorded; a
        // disposed capture no longer owns its weights.
        if (record.Owners.Length != parameters.Count) return ReplayFit.WatchesChanged;
        for (int i = 0; i < parameters.Count; i++)
        {
            s_owner.TryGetValue(parameters[i], out var owner);
            if (!ReferenceEquals(owner, record.Owners[i]) || owner is { _disposed: true }) return ReplayFit.WatchesChanged;
        }
        bool missing = false;
        foreach (var e in record.Entries)
        {
            bool requested;
            lock (e.Capture._gate) requested = e.Capture._gramRequested.Contains(e.Stats.Weight);
            bool computed = e.OutputGradientGram is not null;
            if (computed && !requested) return ReplayFit.ExtraGram;
            if (requested && !computed) missing = true;
        }
        return missing ? ReplayFit.MissingGram : ReplayFit.Exact;
    }

    /// <summary>
    /// The host side of a replayed step: the graph rewrote the recorded buffers (on this step's row sample, which
    /// <see cref="BeginStep"/> refreshed in place), so the statistics describe the current step again.
    /// </summary>
    internal static void ApplyReplay(StepRecord record)
    {
        foreach (var e in record.Entries)
            lock (e.Capture._gate)
            {
                if (e.Capture._disposed) continue;
                var st = e.Stats;
                st.InputRows = e.InputRows;
                st.PreActivationRows = e.PreActivationRows;
                st.PreActivationGradientRows = e.PreActivationGradientRows;
                st.ActivationDerivativeRows = e.ActivationDerivativeRows;
                st.OutputGradientGram = e.OutputGradientGram;
                st.Activation = e.Activation;
                st.Feeder = e.Feeder;
                st.TotalRows = e.TotalRows;
                st.SampledRows = e.SampledRows;
                st.CaptureCount = e.CaptureCount;
                st.Step = e.Capture.StepIndex;
            }
    }

    /// <summary>Stops watching every weight of this capture.</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            foreach (var w in _stats.Keys)
            {
                s_owner.Remove(w);
                Interlocked.Decrement(ref s_watchedCount);
            }
        }
    }
}
