using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

// Differentiable whole-sequence LSTM on the persistent-RNN CUDA kernels (lstm_forward_sequence /
// lstm_backward_sequence): one launch per sequence for the forward and one for the backward, as cuDNN does,
// instead of a per-timestep op chain (the PyTorch-parity LSTM issued ~2,800 kernels per CUDA training step).
public partial class DirectGpuTensorEngine
{

    // Per-layer device caches, keyed by the layer's input-weight tensor: stable across steps (a captured graph
    // bakes the pointers) and never shared between two LSTM layers, so a stacked LSTM's second forward cannot
    // overwrite the first layer's caches before its backward reads them.
    private sealed class LstmTrainCache
    {
        public LstmTrainCache(IDirectGpuBackend backend, int b, int t, int inSize, int h)
        {
            B = b; T = t; In = inSize; H = h;
            AllH = backend.AllocateBuffer((t + 1) * b * h);
            AllC = backend.AllocateBuffer((t + 1) * b * h);
            Gates = backend.AllocateBuffer(t * b * h * 4);
            H0 = backend.AllocateBuffer(b * h);
            C0 = backend.AllocateBuffer(b * h);
            ZeroBias = backend.AllocateBuffer(4 * h);
            FinalH = backend.AllocateBuffer(b * h);
            FinalC = backend.AllocateBuffer(b * h);
            GradH0 = backend.AllocateBuffer(b * h);
            GradC0 = backend.AllocateBuffer(b * h);
            GradBiasHh = backend.AllocateBuffer(4 * h);
            backend.Fill(H0, 0f, b * h);
            backend.Fill(C0, 0f, b * h);
            backend.Fill(ZeroBias, 0f, 4 * h);
        }

        public int B { get; }
        public int T { get; }
        public int In { get; }
        public int H { get; }
        public IGpuBuffer AllH { get; }
        public IGpuBuffer AllC { get; }
        public IGpuBuffer Gates { get; }
        public IGpuBuffer H0 { get; }
        public IGpuBuffer C0 { get; }
        public IGpuBuffer ZeroBias { get; }
        public IGpuBuffer FinalH { get; }
        public IGpuBuffer FinalC { get; }
        public IGpuBuffer GradH0 { get; }
        public IGpuBuffer GradC0 { get; }
        public IGpuBuffer GradBiasHh { get; }

        /// <summary>The [B, T, H] sequence a last-step node's forward writes but does not return; made on first use.</summary>
        public IGpuBuffer? SequenceScratch { get; set; }

        /// <summary>Counts forwards into these buffers; each forward's backward checks it still owns them.</summary>
        public int Generation { get; set; }
    }

    // The forward a recorded node ran, compared with LstmTrainCache.Generation by its backward. One layer run twice
    // in a step (weight sharing, an unrolled loop) writes the same per-layer buffers twice, so the first call's
    // backward would read the second call's activations: silently wrong gradients. The check turns that into an error.
    private sealed class LstmForwardStamp
    {
        public int Generation { get; set; }
    }

    private static void StampLstmForward(LstmTrainCache cache, LstmForwardStamp stamp)
        => stamp.Generation = ++cache.Generation;

    // A backward that accumulates needs its outputs at zero: a stream memset where the backend has one (capturable),
    // a fill otherwise. One that writes them (IFusedLstmSequenceTraining.LstmBackwardOverwritesGradients) needs nothing.
    private static void ZeroLstmGradient(IDirectGpuBackend backend, IGpuBuffer buffer, int length)
    {
        if (backend is IFusedLstmSequenceTraining { LstmBackwardOverwritesGradients: true }) return;
        if (backend is IDeviceZeroFill zero) zero.ZeroBuffer(buffer, length);
        else backend.Fill(buffer, 0f, length);
    }

    private readonly ConditionalWeakTable<object, LstmTrainCache> _lstmTrainCaches = new();

    private LstmTrainCache GetLstmTrainCache(IDirectGpuBackend backend, object key, int b, int t, int inSize, int h)
    {
        if (_lstmTrainCaches.TryGetValue(key, out var c) && c.B == b && c.T == t && c.In == inSize && c.H == h)
            return c;
        var created = new LstmTrainCache(backend, b, t, inSize, h);
        // Remove + Add rather than AddOrUpdate, which net471's ConditionalWeakTable lacks.
        lock (_lstmTrainCaches)
        {
            _lstmTrainCaches.Remove(key);
            _lstmTrainCaches.Add(key, created);
        }
        return created;
    }

    /// <summary>
    /// Differentiable LSTM over a whole sequence: input [B, T, in], weights wIh [4H, in] and wHh [4H, H] with gate
    /// rows in PyTorch order (input, forget, cell, output), one bias [4H]; h0 = c0 = 0. Returns the hidden sequence
    /// [B, T, H], or null when this engine cannot run it (non-float, a backend without
    /// <see cref="IFusedLstmSequenceTraining"/>, H above that backend's limit, other shapes, or a lazy
    /// graph being traced) so the caller keeps its decomposed path. Records one tape node whose backward is the BPTT
    /// kernel.
    /// </summary>
    /// <remarks>
    /// An explicit capability check rather than an assumption: every backend exposes
    /// <c>LstmForwardSequence</c>/<c>LstmBackwardSequence</c>, but only those declaring
    /// <see cref="IFusedLstmSequenceTraining"/> are verified against the contract this op needs (batch-major
    /// [B, T, *], PyTorch gate order, full BPTT). Elsewhere the caller's per-timestep ops run instead, on the device.
    /// </remarks>
    public Tensor<T>? TryLstmSequenceTrain<T>(Tensor<T> input, Tensor<T> wIh, Tensor<T> wHh, Tensor<T> bias)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend)
            || backend is not IFusedLstmSequenceTraining fused
            || input.Rank != 3 || wIh.Rank != 2 || wHh.Rank != 2 || bias.Length != wIh._shape[0])
            return null;
        int b = input._shape[0], t = input._shape[1], inSize = input._shape[2];
        int gateRows = wIh._shape[0], h = gateRows / 4;
        if (gateRows % 4 != 0 || wIh._shape[1] != inSize || wHh._shape[0] != gateRows || wHh._shape[1] != h
            || h <= 0 || h > fused.MaxFusedLstmHidden || b <= 0 || t <= 0)
            return null;

        // No lazy-graph branch: TryGetBackend refuses the backend while a graph is traced (#350), so a trace never
        // reaches here and records the caller's decomposed ops instead.
        var cache = GetLstmTrainCache(backend, wIh, b, t, inSize, h);
        var stamp = new LstmForwardStamp();
        var state = new object[] { cache, stamp };

        var outputTensor = RunLstmForward(input, wIh, wHh, bias, cache);
        StampLstmForward(cache, stamp);
        Autodiff.DifferentiableOps.RecordIfActive("LstmSequenceTrain", outputTensor,
            new[] { input, wIh, wHh, bias }, LstmSequenceTrainBackward<T>, state);
        return outputTensor;
    }

    /// <summary>
    /// Whether a compiled training trace through <c>LstmSequenceForward</c> records one fused LSTM node here (the
    /// active backend runs the fused sequence kernels), so a caller can route its LSTM to that op rather than tracing
    /// a per-timestep chain. An individual call can still decline (other shapes, a hidden size above the backend's
    /// limit, an initial state) and falls back to the decomposed ops.
    /// </summary>
    public bool RecordsFusedLstmSequenceTraining => PlacementBackend is IFusedLstmSequenceTraining;

    /// <summary>
    /// The compiled-training counterpart of <see cref="TryLstmSequenceTrain{T}"/>: under a training trace, records ONE
    /// node whose forward is the persistent-RNN forward kernel and whose backward is the BPTT kernel, as
    /// <c>CpuEngine</c> records its fused LSTM node. Without it the trace kept the per-timestep op chain, which a
    /// captured CUDA graph replayed as ~2,000 kernels, ~750 copies and ~450 memsets per step for a 32-step LSTM.
    /// Returns null (the caller records its decomposed ops) wherever the eager fused path would also decline.
    /// </summary>
    /// <remarks>Both biases are inputs of the node: the kernels sum them, and each receives the bias gradient from the
    /// backward. A recorded add before the node (as the eager path sums them) cost the captured step an add kernel
    /// and, in the backward, a gradient copy per bias.</remarks>
    /// <param name="lastStepOnly">The node's output is the final hidden state [B, H] (written by the forward kernel into
    /// the node's own buffer) and its backward takes that state's gradient alone (<see cref="ILstmLastStepTraining"/>);
    /// the caller checked the backend serves it.</param>
    private Tensor<T>? TryRecordLstmSequenceTrain<T>(Compilation.LazyTensorScope scope, Tensor<T> input,
        Tensor<T> wIh, Tensor<T> wHh, Tensor<T>? bIh, Tensor<T>? bHh, bool lastStepOnly = false)
    {
        using var __gpuOp = EnterGpuOp();
        // PlacementBackend, not GetBackend: the latter refuses every backend while a graph is traced (#350),
        // which is exactly when this records. The kernels run later, when the node executes.
        if (typeof(T) != typeof(float) || PlacementBackend is not IFusedLstmSequenceTraining fused
            || input.Rank != 3 || wIh.Rank != 2 || wHh.Rank != 2)
            return null;
        int b = input._shape[0], t = input._shape[1], inSize = input._shape[2];
        int gateRows = wIh._shape[0], h = gateRows / 4;
        if (gateRows % 4 != 0 || wIh._shape[1] != inSize || wHh._shape[0] != gateRows || wHh._shape[1] != h
            || h <= 0 || h > fused.MaxFusedLstmHidden || b <= 0 || t <= 0
            || (bIh is not null && bIh.Length != gateRows) || (bHh is not null && bHh.Length != gateRows))
            return null;
        if (!scope.BindEngine(this)) return null;

        var bias = bIh ?? bHh ?? new Tensor<T>(new[] { gateRows });
        var secondBias = bIh is not null ? bHh : null;
        var node = new LstmRecordedNode { LastStepOnly = lastStepOnly };

        return scope.RecordVariadic(Compilation.LazyNodeType.Custom, lastStepOnly ? "LstmSequenceTrainLast" : "LstmSequenceTrain",
            secondBias is null ? new[] { input, wIh, wHh, bias } : new[] { input, wIh, wHh, bias, secondBias },
            lastStepOnly ? new[] { b, h } : new[] { b, t, h },
            (eng, output) =>
            {
                var gpu = eng.Cast<DirectGpuTensorEngine>();
                using var __gpuOp = gpu.EnterGpuOp();
                var backend = gpu.GetBackend() ?? throw new InvalidOperationException("No GPU backend.");
                // The cache is resolved when the node runs, with the backend live; it is per layer (keyed by the
                // weight tensor) and stable across steps, so a captured graph keeps valid pointers.
                var cache = gpu.GetLstmTrainCache(backend, wIh, b, t, inSize, h);
                node.Cache = cache;
                var result = gpu.RunLstmForward(input, wIh, wHh, bias, cache, secondBias, lastStepOnly);
                StampLstmForward(cache, node.Stamp);
                CopyResultInto(eng, result, output);
            },
            LstmSequenceTrainRecordedBackward<T>, new object[] { node });
    }

    // What a recorded node's forward leaves for its backward: the cache it wrote and the forward it ran.
    private sealed class LstmRecordedNode
    {
        public LstmTrainCache? Cache { get; set; }
        public LstmForwardStamp Stamp { get; } = new();
        public bool LastStepOnly { get; init; }
    }

    private static void LstmSequenceTrainRecordedBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, System.Collections.Generic.Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var node = (LstmRecordedNode)savedState[0];
        var cache = node.Cache ?? throw new InvalidOperationException("The fused GPU LSTM node's backward ran before its forward.");
        LstmSequenceTrainBackward(gradOutput, inputs, output, new object[] { cache, node.Stamp, node.LastStepOnly }, engine, grads);
    }
    // secondBias: the hidden-hidden bias, summed with bias by the kernel; the cache's zero bias when there is one bias.
    // lastStepOnly: the result is the final hidden state [B, H], written by the forward into its own buffer; the sequence
    // goes to the cache's scratch.
    private Tensor<T> RunLstmForward<T>(Tensor<T> input, Tensor<T> wIh, Tensor<T> wHh, Tensor<T> bias, LstmTrainCache c,
        Tensor<T>? secondBias = null, bool lastStepOnly = false)
    {
        using var __gpuOp = EnterGpuOp();
        var backend = GetBackend() ?? throw new InvalidOperationException("No GPU backend.");
        var inputC = input.IsContiguous ? input : input.Contiguous();
        using var bufInput = new QueuedLease(backend, GetOrAllocateBuffer(backend, inputC));
        using var bufWih = new QueuedLease(backend, GetWeightBufferPreferResident(backend, wIh, PersistentTensorRole.Weights));
        using var bufWhh = new QueuedLease(backend, GetWeightBufferPreferResident(backend, wHh, PersistentTensorRole.Weights));
        using var bufBias = new QueuedLease(backend, GetWeightBufferPreferResident(backend, bias, PersistentTensorRole.Biases));
        using var bufBias2 = new QueuedLease(backend, secondBias is null ? default : GetWeightBufferPreferResident(backend, secondBias, PersistentTensorRole.Biases));
        int n = lastStepOnly ? c.B * c.H : c.B * c.T * c.H;
        IGpuBuffer? seqScratch = lastStepOnly ? (c.SequenceScratch ??= backend.AllocateBuffer(c.B * c.T * c.H)) : null;
        // The forward writes every output element.
        var output = AllocateFullyWrittenOutputBuffer(backend, n);
        try
        {
            backend.LstmForwardSequence(bufInput.Buffer, c.H0, c.C0, bufWih.Buffer, bufWhh.Buffer, bufBias.Buffer,
                secondBias is null ? c.ZeroBias : bufBias2.Buffer,
                seqScratch ?? output.Buffer, lastStepOnly ? output.Buffer : c.FinalH, c.FinalC,
                c.AllH, c.AllC, c.Gates, c.T, c.B, c.In, c.H);
            var result = DeferTensorResult<T>(backend, output.Buffer, n, lastStepOnly ? new[] { c.B, c.H } : new[] { c.B, c.T, c.H });
            output.RelinquishOwnership();
            return result;
        }
        finally { output.DisposeAfterQueuedUse(backend); }
    }

    private static void LstmSequenceTrainBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, System.Collections.Generic.Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var gpu = engine.Cast<DirectGpuTensorEngine>();
        var c = (LstmTrainCache)savedState[0];
        var stamp = (LstmForwardStamp)savedState[1];
        bool lastStepOnly = savedState.Length > 2 && savedState[2] is true;
        if (stamp.Generation != c.Generation)
        {
            throw new InvalidOperationException(
                "The fused GPU LSTM ran this layer's forward again before this call's backward, and both calls share "
                + "one set of activation buffers, so these gradients would come from the later call. Run one forward "
                + "per layer per step on this path, or train the layer through the per-timestep ops.");
        }
        using var __gpuOp = gpu.EnterGpuOp();
        var backend = gpu.GetBackend() ?? throw new InvalidOperationException("No GPU backend.");
        var input = inputs[0]; var wIh = inputs[1]; var wHh = inputs[2];

        var gradOutC = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
        using var bufGradOut = new QueuedLease(backend, gpu.GetOrAllocateBuffer(backend, gradOutC));
        var inputC = input.IsContiguous ? input : input.Contiguous();
        using var bufInput = new QueuedLease(backend, gpu.GetOrAllocateBuffer(backend, inputC));
        using var bufWih = new QueuedLease(backend, gpu.GetWeightBufferPreferResident(backend, wIh, PersistentTensorRole.Weights));
        using var bufWhh = new QueuedLease(backend, gpu.GetWeightBufferPreferResident(backend, wHh, PersistentTensorRole.Weights));

        int nIn = c.B * c.T * c.In, nWih = 4 * c.H * c.In, nWhh = 4 * c.H * c.H, nBias = 4 * c.H;
        // Allocate uninitialized: an overwriting backward needs no zero-fill, and an accumulating backward is
        // zeroed once below by ZeroLstmGradient (avoiding a double zero-fill on AllocateOutputBuffer).
        bool secondBias = inputs.Length > 4;
        OwnedBuffer gIn = default, gWih = default, gWhh = default, gBias = default, gBiasHh = default;
        try
        {
            gIn = AllocateFullyWrittenOutputBuffer(backend, nIn);
            gWih = AllocateFullyWrittenOutputBuffer(backend, nWih);
            gWhh = AllocateFullyWrittenOutputBuffer(backend, nWhh);
            gBias = AllocateFullyWrittenOutputBuffer(backend, nBias);
            // A recorded node may carry the hidden-hidden bias as a fifth input; it receives the backend's gradBiasHh.
            if (secondBias) gBiasHh = AllocateFullyWrittenOutputBuffer(backend, nBias);
            var biasHhTarget = secondBias ? gBiasHh.Buffer : c.GradBiasHh;
            // Zeroed first unless the backend's backward writes them (ZeroLstmGradient).
            ZeroLstmGradient(backend, gIn.Buffer, nIn);
            ZeroLstmGradient(backend, gWih.Buffer, nWih);
            ZeroLstmGradient(backend, gWhh.Buffer, nWhh);
            ZeroLstmGradient(backend, gBias.Buffer, nBias);
            ZeroLstmGradient(backend, biasHhTarget, nBias);

            if (lastStepOnly)
                ((ILstmLastStepTraining)backend).LstmBackwardLastStep(bufGradOut.Buffer, c.AllH, c.AllC, c.Gates, c.H0, c.C0,
                    bufWih.Buffer, bufWhh.Buffer, bufInput.Buffer,
                    gIn.Buffer, c.GradH0, c.GradC0, gWih.Buffer, gWhh.Buffer, gBias.Buffer, biasHhTarget,
                    c.T, c.B, c.In, c.H);
            else
                backend.LstmBackwardSequence(bufGradOut.Buffer, c.AllH, c.AllC, c.Gates, c.H0, c.C0,
                    bufWih.Buffer, bufWhh.Buffer, bufInput.Buffer,
                    gIn.Buffer, c.GradH0, c.GradC0, gWih.Buffer, gWhh.Buffer, gBias.Buffer, biasHhTarget,
                    c.T, c.B, c.In, c.H);

            var gradInput = gpu.DeferTensorResult<T>(backend, gIn.Buffer, nIn, new[] { c.B, c.T, c.In }); gIn.RelinquishOwnership();
            var gradWih = gpu.DeferTensorResult<T>(backend, gWih.Buffer, nWih, new[] { 4 * c.H, c.In }); gWih.RelinquishOwnership();
            var gradWhh = gpu.DeferTensorResult<T>(backend, gWhh.Buffer, nWhh, new[] { 4 * c.H, c.H }); gWhh.RelinquishOwnership();
            var gradBias = gpu.DeferTensorResult<T>(backend, gBias.Buffer, nBias, new[] { 4 * c.H }); gBias.RelinquishOwnership();

            Autodiff.DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
            Autodiff.DifferentiableOps.AccumulateGrad(grads, inputs[1], gradWih, engine);
            Autodiff.DifferentiableOps.AccumulateGrad(grads, inputs[2], gradWhh, engine);
            Autodiff.DifferentiableOps.AccumulateGrad(grads, inputs[3], gradBias, engine);
            if (secondBias)
            {
                var gradBiasHh = gpu.DeferTensorResult<T>(backend, gBiasHh.Buffer, nBias, new[] { 4 * c.H });
                gBiasHh.RelinquishOwnership();
                Autodiff.DifferentiableOps.AccumulateGrad(grads, inputs[4], gradBiasHh, engine);
            }
        }
        finally
        {
            gBiasHh.DisposeAfterQueuedUse(backend);
            gBias.DisposeAfterQueuedUse(backend);
            gWhh.DisposeAfterQueuedUse(backend);
            gWih.DisposeAfterQueuedUse(backend);
            gIn.DisposeAfterQueuedUse(backend);
        }
    }
}
