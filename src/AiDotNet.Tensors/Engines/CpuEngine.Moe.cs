// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using MoeTemplate = AiDotNet.Tensors.Engines.DirectGpu.MoeKernelTemplate;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// The fused SwiGLU mixture-of-experts layer: routing, the expert projections, and the gated combine as one op with one
/// tape node.
/// </summary>
public static class MixtureOfExperts
{
    /// <summary>
    /// <c>y[t] = sum over the top-k experts e of t: gate[t, e] * (silu(x[t] w1[e]) * (x[t] w3[e])) w2[e]</c>.
    /// </summary>
    /// <param name="engine">The engine; a DirectGpu engine runs every step on the device without a host round trip.</param>
    /// <param name="x">Token rows [N, D].</param>
    /// <param name="scores">Routing scores [N, G] (for example sigmoid(x w_router)); differentiable through the gates.</param>
    /// <param name="selectionBias">Optional [G] bias added to the scores for expert selection only (auxiliary-loss-free
    /// load balancing); it never enters the gates and gets no gradient.</param>
    /// <param name="w1">Gate projections [G, D, F].</param>
    /// <param name="w3">Up projections [G, D, F].</param>
    /// <param name="w2">Down projections [G, F, D].</param>
    /// <param name="topK">Experts per token (1 to 16, at most G).</param>
    /// <param name="sequences">The token rows split evenly into this many sequences, for <paramref name="loads"/>.</param>
    /// <param name="loads">[sequences, G]: the tokens each sequence sent to each expert (not differentiable).</param>
    /// <returns>[N, D]. Gates are the selected scores divided by their sum; ties in selection go to the lower expert.
    /// Gradients flow to x, scores, w1, w3 and w2 (first order).</returns>
    public static Tensor<T> SwiGluExperts<T>(IEngine engine, Tensor<T> x, Tensor<T> scores, Tensor<T>? selectionBias,
        Tensor<T> w1, Tensor<T> w3, Tensor<T> w2, int topK, int sequences, out Tensor<T> loads)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        return (engine.As<CpuEngine>() ?? new CpuEngine()).MoeSwiGlu(x, scores, selectionBias, w1, w3, w2, topK, sequences, out loads);
    }
}

/// <summary>The tensors a fused MoE forward keeps for its backward.</summary>
internal sealed class MoeSaved : IOwnedSavedStateTensorContainer
{
    internal MoeSaved(int n, int d, int g, int k, int f, int b) => Shape = new DirectGpu.MoeShape(n, d, g, k, f, b);

    internal DirectGpu.MoeShape Shape { get; }

    // Host forward: every intermediate in double.
    internal double[]? Gates, Ssum, H13, O;
    internal int[]? Ids, Perm, Pos, Ends;

    // Device forward: the same intermediates as resident float tensors (indices as floats).
    internal DirectGpu.IDirectGpuBackend? DeviceBackend;
    internal Tensor<float>? DIds, DGates, DSsum, DPerm, DPos, DEnds, DH13, DO;

    private object[]? _cachedSavedValues;

    IReadOnlyList<object> ISavedStateTensorContainer.SavedStateValues
    {
        get
        {
            if (_cachedSavedValues is not null) return _cachedSavedValues;
            var list = new List<object>(8);
            if (DIds is not null) list.Add(DIds);
            if (DGates is not null) list.Add(DGates);
            if (DSsum is not null) list.Add(DSsum);
            if (DPerm is not null) list.Add(DPerm);
            if (DPos is not null) list.Add(DPos);
            if (DEnds is not null) list.Add(DEnds);
            if (DH13 is not null) list.Add(DH13);
            if (DO is not null) list.Add(DO);
            _cachedSavedValues = list.Count == 0 ? Array.Empty<object>() : list.ToArray();
            return _cachedSavedValues;
        }
    }
}

public partial class CpuEngine
{
    internal static void ValidateMoe<T>(Tensor<T> x, Tensor<T> scores, Tensor<T>? bias, Tensor<T> w1, Tensor<T> w3,
        Tensor<T> w2, int topK, int sequences, out int n, out int d, out int g, out int f)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (scores is null) throw new ArgumentNullException(nameof(scores));
        if (w1 is null) throw new ArgumentNullException(nameof(w1));
        if (w3 is null) throw new ArgumentNullException(nameof(w3));
        if (w2 is null) throw new ArgumentNullException(nameof(w2));
        if (x.Rank != 2 || scores.Rank != 2 || w1.Rank != 3 || w3.Rank != 3 || w2.Rank != 3)
            throw new ArgumentException("Expected x [N, D], scores [N, G], w1/w3 [G, D, F] and w2 [G, F, D].");
        n = x._shape[0]; d = x._shape[1]; g = w1._shape[0]; f = w1._shape[2];
        if (scores._shape[0] != n || scores._shape[1] != g) throw new ArgumentException($"scores must be [{n}, {g}].", nameof(scores));
        if (w1._shape[1] != d || w3._shape[0] != g || w3._shape[1] != d || w3._shape[2] != f)
            throw new ArgumentException($"w1 and w3 must be [{g}, {d}, {f}].", nameof(w3));
        if (w2._shape[0] != g || w2._shape[1] != f || w2._shape[2] != d)
            throw new ArgumentException($"w2 must be [{g}, {f}, {d}].", nameof(w2));
        if (bias is not null && (bias.Length != g)) throw new ArgumentException($"selectionBias must hold {g} values.", nameof(bias));
        if (topK < 1 || topK > Math.Min(g, MoeTemplate.MaxTopK))
            throw new ArgumentOutOfRangeException(nameof(topK), $"topK must be in [1, {Math.Min(g, MoeTemplate.MaxTopK)}].");
        if (sequences < 1 || n % sequences != 0)
            throw new ArgumentOutOfRangeException(nameof(sequences), "sequences must divide the token rows.");
    }

    /// <summary>The fused MoE forward (<see cref="MixtureOfExperts.SwiGluExperts"/>); the host computes in double.</summary>
    internal Tensor<T> MoeSwiGlu<T>(Tensor<T> x, Tensor<T> scores, Tensor<T>? bias, Tensor<T> w1, Tensor<T> w3,
        Tensor<T> w2, int topK, int sequences, out Tensor<T> loads)
    {
        // In a compiled training or inference trace the op is one node that re-runs every step: routing, loads and output follow
        // each step's inputs and the current selection bias. (Run eagerly at trace time instead, it froze into the
        // plan as a constant - the capture batch's output and loads every step, and no gradient to its inputs.) The
        // node's backward reads the intermediates its own forward kept that step, so it costs no second forward.
        if (GraphMode.IsActive)
        {
            var slot = new MoeSavedSlot<T>();
            if (TryRecordCompiledOp<T, Tensor<T>>("MoeSwiGlu", new[] { x, scores, bias, w1, w3, w2 },
                    eng =>
                    {
                        var y = (eng.TryGet<CpuEngine>(out var replayEngine) ? replayEngine : this).MoeSwiGluForward(x, scores, bias, w1, w3, w2, topK, sequences,
                            keepSaved: true, out slot.Loads, out slot.Saved);
                        return (y, slot.Loads);
                    },
                    static (eng, fresh, held) => { },
                    out var recorded, out var tracedLoads,
                    backward: (gradOutput, inputs, output, savedState, engine, grads) =>
                    {
                        if (slot.Saved is not { } replaySaved)
                            throw new InvalidOperationException("Compiled MoeSwiGlu backward ran before its forward populated saved intermediates.");
                        AccumulateMoeGradients(gradOutput, x, scores, w1, w3, w2, replaySaved, engine, grads);
                    },
                    // A decode plan replays it too: the loads node below reads each replay's loads, as in training.
                    inInferenceTrace: true)
                && GraphMode.Current is { } scope)
            {
                // The loads are a node of their own, downstream of the op: a consumer (the selection-bias update) then
                // runs after each step's routing and reads that step's loads. As a bare tensor they had no producer in the
                // graph, so nothing ordered their readers after the op.
                loads = scope.RecordMaterializedUnary(LazyNodeType.Custom, "MoeSwiGluLoads", recorded,
                    (Tensor<T>)tracedLoads.CloneDeepCopy(),
                    (eng, output) =>
                    {
                        if (slot.Loads is not { } replayLoads)
                            throw new InvalidOperationException("Compiled MoeSwiGluLoads ran before MoeSwiGlu populated routing loads.");
                        DirectGpuTensorEngine.CopyResultInto(eng, replayLoads, output);
                    });
                return recorded;
            }
        }

        var result = MoeSwiGluForward(x, scores, bias, w1, w3, w2, topK, sequences,
            keepSaved: DifferentiableOps.IsRecording<T>(), out loads, out var saved);
        if (saved is not null) RecordMoe(result, x, scores, w1, w3, w2, saved);
        return result;
    }

    /// <summary>The intermediates of the latest replay of a recorded MoE node, for that node's backward.</summary>
    private sealed class MoeSavedSlot<T>
    {
        internal MoeSaved? Saved;
        internal Tensor<T>? Loads;
    }

    /// <summary>
    /// The fused MoE forward without recording: returns the output and the loads, and (when <paramref name="keepSaved"/>)
    /// the intermediates its backward needs. The host computes in double.
    /// </summary>
    internal virtual Tensor<T> MoeSwiGluForward<T>(Tensor<T> x, Tensor<T> scores, Tensor<T>? bias, Tensor<T> w1, Tensor<T> w3,
        Tensor<T> w2, int topK, int sequences, bool keepSaved, out Tensor<T> loads, out MoeSaved? saved)
        => MoeSwiGluHostForward(x, scores, bias, w1, w3, w2, topK, sequences, keepSaved, out loads, out saved);

    /// <summary>The host forward, also returning what it keeps for the backward.</summary>
    internal Tensor<T> MoeSwiGluHost<T>(Tensor<T> x, Tensor<T> scores, Tensor<T>? bias, Tensor<T> w1, Tensor<T> w3,
        Tensor<T> w2, int topK, int sequences, out Tensor<T> loads, out MoeSaved saved)
    {
        var output = MoeSwiGluHostForward(x, scores, bias, w1, w3, w2, topK, sequences, keepSaved: true, out loads, out var hostSaved);
        if (hostSaved is null)
            throw new InvalidOperationException("MoeSwiGluHostForward did not populate saved intermediates.");
        saved = hostSaved;
        RecordMoe(output, x, scores, w1, w3, w2, saved);
        return output;
    }

    private Tensor<T> MoeSwiGluHostForward<T>(Tensor<T> x, Tensor<T> scores, Tensor<T>? bias, Tensor<T> w1, Tensor<T> w3,
        Tensor<T> w2, int topK, int sequences, bool keepSaved, out Tensor<T> loads, out MoeSaved? saved)
    {
        ValidateMoe(x, scores, bias, w1, w3, w2, topK, sequences, out int n, out int d, out int g, out int f);
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousOutput);
        var ops = MathHelper.GetNumericOperations<T>();
        var dPool = ArrayPool<double>.Shared;
        var iPool = ArrayPool<int>.Shared;
        int nk = n * topK;
        int loadLen = sequences * g;
        int yLen = n * d;

        double[]? X = null, S = null, W1 = null, W3 = null, W2 = null, Bv = null;
        int[]? ids = null, ends = null, perm = null, pos = null;
        double[]? gates = null, ssum = null, load = null, o = null, y = null;
        double[]? h13 = null;
        try
        {
            X = RentMoeHost(x, ops);
            S = RentMoeHost(scores, ops);
            W1 = RentMoeHost(w1, ops);
            W3 = RentMoeHost(w3, ops);
            W2 = RentMoeHost(w2, ops);
            Bv = bias is null ? null : RentMoeHost(bias, ops);

            ids = keepSaved ? new int[nk] : iPool.Rent(nk);
            gates = keepSaved ? new double[nk] : dPool.Rent(nk);
            ssum = keepSaved ? new double[n] : dPool.Rent(n);
            RouteTokensHost(S, Bv, n, g, topK, ids, gates, ssum);

            ends = keepSaved ? new int[g] : iPool.Rent(g);
            perm = keepSaved ? new int[nk] : iPool.Rent(nk);
            pos = keepSaved ? new int[nk] : iPool.Rent(nk);
            load = dPool.Rent(loadLen);
            SortSlotsByExpertHost(ids, nk, g, sequences, ends, perm, pos, load);

            h13 = keepSaved ? new double[nk * 2 * f] : null;
            o = keepSaved ? new double[nk * d] : dPool.Rent(nk * d);
            y = dPool.Rent(yLen);
            ComputeSwiGluExpertProjectionsHost(X, W1, W3, W2, perm, ids, pos, gates, n, d, topK, f, h13, o, y);

            if (keepSaved)
            {
                saved = new MoeSaved(n, d, g, topK, f, sequences)
                {
                    Ids = ids, Gates = gates, Ssum = ssum, Perm = perm, Pos = pos, Ends = ends, H13 = h13, O = o,
                };
            }
            else
            {
                saved = null;
            }
            loads = MoeTensor(load, loadLen, new[] { sequences, g }, ops);
            return MoeTensor(y, yLen, new[] { n, d }, ops);
        }
        finally
        {
            if (X is not null) dPool.Return(X);
            if (S is not null) dPool.Return(S);
            if (W1 is not null) dPool.Return(W1);
            if (W3 is not null) dPool.Return(W3);
            if (W2 is not null) dPool.Return(W2);
            if (Bv is not null) dPool.Return(Bv);
            if (load is not null) dPool.Return(load);
            if (y is not null) dPool.Return(y);
            if (!keepSaved)
            {
                if (ids is not null) iPool.Return(ids);
                if (gates is not null) dPool.Return(gates);
                if (ssum is not null) dPool.Return(ssum);
                if (ends is not null) iPool.Return(ends);
                if (perm is not null) iPool.Return(perm);
                if (pos is not null) iPool.Return(pos);
                if (o is not null) dPool.Return(o);
            }
        }
    }

    private static void RouteTokensHost(double[] S, double[]? Bv, int n, int g, int topK,
        int[] ids, double[] gates, double[] ssum)
    {
        Span<double> bv = stackalloc double[topK];
        Span<int> bi = stackalloc int[topK];
        for (int t = 0; t < n; t++)
            RouteSingleTokenHost(S, Bv, t, g, topK, bv, bi, ids, gates, ssum);
    }

    private static void RouteSingleTokenHost(double[] S, double[]? Bv, int t, int g, int topK,
        Span<double> bv, Span<int> bi, int[] ids, double[] gates, double[] ssum)
    {
        for (int j = 0; j < topK; j++) { bv[j] = double.NegativeInfinity; bi[j] = 0; }
        for (int e = 0; e < g; e++)
        {
            double v = S[t * g + e] + (Bv is null ? 0 : Bv[e]);
            if (v > bv[topK - 1])
            {
                int p = topK - 1;
                while (p > 0 && bv[p - 1] < v) { bv[p] = bv[p - 1]; bi[p] = bi[p - 1]; p--; }
                bv[p] = v;
                bi[p] = e;
            }
        }
        FinalizeTokenGatesHost(S, t, g, topK, bi, ids, gates, ssum);
    }

    private static void FinalizeTokenGatesHost(double[] S, int t, int g, int topK,
        Span<int> bi, int[] ids, double[] gates, double[] ssum)
    {
        double s = 0;
        for (int j = 0; j < topK; j++) s += S[t * g + bi[j]];
        for (int j = 0; j < topK; j++)
        {
            ids[t * topK + j] = bi[j];
            gates[t * topK + j] = S[t * g + bi[j]] / s;
        }
        ssum[t] = s;
    }

    private static void SortSlotsByExpertHost(int[] ids, int nk, int g, int sequences,
        int[] ends, int[] perm, int[] pos, double[] load)
    {
        Array.Clear(ends, 0, g);
        Array.Clear(load, 0, sequences * g);
        int sps = nk / sequences;
        for (int sl = 0; sl < nk; sl++)
        {
            int e = ids[sl];
            ends[e]++;
            load[(sl / sps) * g + e]++;
        }
        int[]? rentedNext = g > 64 ? ArrayPool<int>.Shared.Rent(g) : null;
        try
        {
            Span<int> next = rentedNext is not null ? rentedNext.AsSpan(0, g) : stackalloc int[g];
            next[0] = 0;
            for (int e = 1; e < g; e++)
            {
                ends[e] += ends[e - 1];
                next[e] = ends[e - 1];
            }
            for (int sl = 0; sl < nk; sl++) { int p = next[ids[sl]]++; perm[p] = sl; pos[sl] = p; }
        }
        finally
        {
            if (rentedNext is not null) ArrayPool<int>.Shared.Return(rentedNext);
        }
    }

    private static void ComputeSwiGluExpertProjectionsHost(double[] X, double[] W1, double[] W3, double[] W2,
        int[] perm, int[] ids, int[] pos, double[] gates, int n, int d, int topK, int f,
        double[]? h13, double[] o, double[] y)
    {
        int nk = n * topK;
        var act = ArrayPool<double>.Shared.Rent(f);
        try
        {
            for (int r = 0; r < nk; r++)
                EvaluateSortedSlotHost(X, W1, W3, W2, perm[r] / topK, ids[perm[r]], r, d, f, act, h13, o);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(act);
        }

        Array.Clear(y, 0, n * d);
        for (int t = 0; t < n; t++)
            for (int j = 0; j < topK; j++)
            {
                int sl = t * topK + j, p = pos[sl];
                double gVal = gates[sl];
                for (int c = 0; c < d; c++) y[t * d + c] += gVal * o[p * d + c];
            }
    }

    private static void EvaluateSortedSlotHost(double[] X, double[] W1, double[] W3, double[] W2,
        int tok, int e, int r, int d, int f, double[] act, double[]? h13, double[] o)
    {
        int f2 = 2 * f;
        for (int c = 0; c < f; c++)
        {
            double a1 = 0, a3 = 0;
            for (int q = 0; q < d; q++)
            {
                double xv = X[tok * d + q];
                a1 += xv * W1[(e * d + q) * f + c];
                a3 += xv * W3[(e * d + q) * f + c];
            }
            if (h13 is not null)
            {
                h13[r * f2 + c] = a1;
                h13[r * f2 + f + c] = a3;
            }
            act[c] = Silu(a1) * a3;
        }
        for (int c = 0; c < d; c++)
        {
            double a = 0;
            for (int q = 0; q < f; q++) a += act[q] * W2[(e * f + q) * d + c];
            o[r * d + c] = a;
        }
    }

    private protected static void RecordMoe<T>(Tensor<T> output, Tensor<T> x, Tensor<T> scores, Tensor<T> w1, Tensor<T> w3,
        Tensor<T> w2, MoeSaved saved) =>
        DifferentiableOps.RecordIfActive("MoeSwiGlu", output, new[] { x, scores, w1, w3, w2 }, MoeSwiGluBackward<T>,
            new object[] { saved });

    internal static void MoeSwiGluBackward<T>(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var saved = (MoeSaved)savedState[0];
        var gradEngine = ResolveMoeGradEngine(engine, saved);
        var (dx, ds, dw1, dw3, dw2) = gradEngine.MoeSwiGluGradients(gradOutput, inputs[0], inputs[2], inputs[3], inputs[4], saved);
        var outs = new[] { dx, ds, dw1, dw3, dw2 };
        var gpuUnused = !DifferentiableOps._isBackwardCreateGraph ? gradEngine.As<DirectGpuTensorEngine>() : null;
        for (int i = 0; i < 5; i++)
        {
            if (DifferentiableOps.IsGradientRequired(inputs[i]))
                DifferentiableOps.AccumulateGrad(grads, inputs[i], outs[i], engine);
            else
                gpuUnused?.ReleaseDeadDeviceStorage(outs[i], afterQueuedWork: true);
        }
    }

    // A compiled MoE node's backward: the plan keeps the gradients it needs (the selection bias gets none).
    private static void AccumulateMoeGradients<T>(Tensor<T> gradOutput, Tensor<T> x, Tensor<T> scores, Tensor<T> w1,
        Tensor<T> w3, Tensor<T> w2, MoeSaved saved, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var (dx, ds, dw1, dw3, dw2) = ResolveMoeGradEngine(engine, saved).MoeSwiGluGradients(gradOutput, x, w1, w3, w2, saved);
        DifferentiableOps.AccumulateGrad(grads, x, dx, engine);
        DifferentiableOps.AccumulateGrad(grads, scores, ds, engine);
        DifferentiableOps.AccumulateGrad(grads, w1, dw1, engine);
        DifferentiableOps.AccumulateGrad(grads, w3, dw3, engine);
        DifferentiableOps.AccumulateGrad(grads, w2, dw2, engine);
    }

    private static CpuEngine ResolveMoeGradEngine(IEngine tapeEngine, MoeSaved saved)
    {
        if (saved.DH13 is not null)
        {
            if (tapeEngine.TryGet<DirectGpuTensorEngine>(out var tapeGpu) && !tapeGpu.IsDisposed
                && (saved.DeviceBackend is null
                    || ReferenceEquals(tapeGpu.PlacementBackend, saved.DeviceBackend)
                    || ReferenceEquals(tapeGpu.QueryBackend, saved.DeviceBackend)))
                return tapeGpu;

            var owner = DirectGpuTensorEngine.EngineOwning(saved.DeviceBackend ?? saved.DH13._gpuBackend);
            if (owner is not null && !owner.IsDisposed)
                return owner;

            if (AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var currentGpu) && !currentGpu.IsDisposed
                && (saved.DeviceBackend is null || ReferenceEquals(currentGpu.PlacementBackend, saved.DeviceBackend)))
                return currentGpu;

            if (tapeEngine.TryGet<DirectGpuTensorEngine>(out var fallbackGpu))
                return fallbackGpu;
        }
        return tapeEngine.As<CpuEngine>() ?? new CpuEngine();
    }

    /// <summary>Gradients of the fused MoE (dx, dscores, dw1, dw3, dw2) from the saved forward; the host computes in double.</summary>
    internal virtual (Tensor<T> Dx, Tensor<T> Ds, Tensor<T> Dw1, Tensor<T> Dw3, Tensor<T> Dw2) MoeSwiGluGradients<T>(
        Tensor<T> dy, Tensor<T> x, Tensor<T> w1, Tensor<T> w3, Tensor<T> w2, MoeSaved saved)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var s = saved.Shape;
        int n = s.N, d = s.D, g = s.G, k = s.K, f = s.F, nk = s.NK, f2 = 2 * f;
        if (saved.H13 is null || saved.Ids is null || saved.Gates is null || saved.Ssum is null
            || saved.Perm is null || saved.Pos is null || saved.O is null)
            throw new InvalidOperationException("The fused MoE forward ran on a device or without saved host state; its gradients need host saved state.");
        var ids = saved.Ids; var gates = saved.Gates; var ssum = saved.Ssum; var perm = saved.Perm; var pos = saved.Pos;
        var h13 = saved.H13; var o = saved.O;
        var dPool = ArrayPool<double>.Shared;
        int dsLen = n * g, dxLen = n * d, wLen = g * d * f;
        double[]? DY = null, X = null, W1 = null, W3 = null, W2 = null;
        double[]? ds = null, dx = null, dw1 = null, dw3 = null, dw2 = null, dh1 = null, dh3 = null;
        try
        {
            DY = RentMoeHost(dy, ops);
            X = RentMoeHost(x, ops);
            W1 = RentMoeHost(w1, ops);
            W3 = RentMoeHost(w3, ops);
            W2 = RentMoeHost(w2, ops);
            ds = dPool.Rent(dsLen);
            dx = dPool.Rent(dxLen);
            dw1 = dPool.Rent(wLen);
            dw3 = dPool.Rent(wLen);
            dw2 = dPool.Rent(wLen);
            dh1 = dPool.Rent(f);
            dh3 = dPool.Rent(f);
            Array.Clear(ds, 0, dsLen);
            Array.Clear(dx, 0, dxLen);
            Array.Clear(dw1, 0, wLen);
            Array.Clear(dw3, 0, wLen);
            Array.Clear(dw2, 0, wLen);

            Span<double> dg = stackalloc double[k];
            for (int t = 0; t < n; t++)
            {
                double dot = 0;
                for (int j = 0; j < k; j++)
                {
                    int sl = t * k + j, p = pos[sl]; double a = 0;
                    for (int c = 0; c < d; c++) a += o[p * d + c] * DY[t * d + c];
                    dg[j] = a; dot += a * gates[sl];
                }
                for (int j = 0; j < k; j++) ds[t * g + ids[t * k + j]] = (dg[j] - dot) / ssum[t];
            }

            for (int r = 0; r < nk; r++)
            {
                int sl = perm[r], tok = sl / k, e = ids[sl];
                double gate = gates[sl];
                for (int c = 0; c < f; c++)
                {
                    double a = 0;
                    for (int q = 0; q < d; q++) a += gate * DY[tok * d + q] * W2[(e * f + c) * d + q];
                    double h = h13[r * f2 + c], u = h13[r * f2 + f + c], sg = 1 / (1 + Math.Exp(-h));
                    dh1[c] = a * u * sg * (1 + h * (1 - sg));
                    dh3[c] = a * h * sg;
                    double act = h * sg * u;
                    for (int q = 0; q < d; q++) dw2[(e * f + c) * d + q] += act * gate * DY[tok * d + q];
                }
                for (int q = 0; q < d; q++)
                {
                    double a = 0, xv = X[tok * d + q];
                    for (int c = 0; c < f; c++)
                    {
                        a += dh1[c] * W1[(e * d + q) * f + c] + dh3[c] * W3[(e * d + q) * f + c];
                        dw1[(e * d + q) * f + c] += xv * dh1[c];
                        dw3[(e * d + q) * f + c] += xv * dh3[c];
                    }
                    dx[tok * d + q] += a;
                }
            }
            return (MoeTensor(dx, dxLen, new[] { n, d }, ops), MoeTensor(ds, dsLen, new[] { n, g }, ops), MoeTensor(dw1, wLen, new[] { g, d, f }, ops),
                MoeTensor(dw3, wLen, new[] { g, d, f }, ops), MoeTensor(dw2, wLen, new[] { g, f, d }, ops));
        }
        finally
        {
            if (DY is not null) dPool.Return(DY);
            if (X is not null) dPool.Return(X);
            if (W1 is not null) dPool.Return(W1);
            if (W3 is not null) dPool.Return(W3);
            if (W2 is not null) dPool.Return(W2);
            if (ds is not null) dPool.Return(ds);
            if (dx is not null) dPool.Return(dx);
            if (dw1 is not null) dPool.Return(dw1);
            if (dw3 is not null) dPool.Return(dw3);
            if (dw2 is not null) dPool.Return(dw2);
            if (dh1 is not null) dPool.Return(dh1);
            if (dh3 is not null) dPool.Return(dh3);
        }
    }

    private static double Silu(double h) => h / (1 + Math.Exp(-h));

    [ScalarKernel("The host reference computes in double; each element converts once on entry and once on exit.")]
    private static double[] RentMoeHost<T>(Tensor<T> t, INumericOperations<T> ops)
    {
        var contig = t.IsContiguous ? t : t.Contiguous();
        using var lease = contig.Lease();
        var span = lease.Span;
        var r = ArrayPool<double>.Shared.Rent(span.Length);
        try
        {
            for (int i = 0; i < span.Length; i++) r[i] = ops.ToDouble(span[i]);
        }
        catch
        {
            // ToDouble throws for a non-scalar element; the caller owns the buffer only once it is filled.
            ArrayPool<double>.Shared.Return(r);
            throw;
        }
        return r;
    }

    [ScalarKernel("The host reference computes in double; each element converts once on entry and once on exit.")]
    private static Tensor<T> MoeTensor<T>(double[] v, int length, int[] shape, INumericOperations<T> ops)
    {
        var r = new Tensor<T>(shape);
        var data = r.GetDataArray();
        for (int i = 0; i < length; i++) data[i] = ops.FromDouble(v[i]);
        return r;
    }
}
