// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <inheritdoc/>
    public virtual Tensor<T> GruSequenceForward<T>(Tensor<T> input, Tensor<T>? h0, Tensor<T> wIh, Tensor<T> wHh,
        Tensor<T>? bIh, Tensor<T>? bHh, bool returnSequences = false, bool resetAfter = true)
        => GruSequenceForward(input, h0, wIh, wHh, bIh, bHh, out _, returnSequences, resetAfter);

    /// <inheritdoc/>
    public virtual Tensor<T> GruSequenceForward<T>(Tensor<T> input, Tensor<T>? h0, Tensor<T> wIh, Tensor<T> wHh,
        Tensor<T>? bIh, Tensor<T>? bHh, out Tensor<T> finalHidden, bool returnSequences = false, bool resetAfter = true)
    {
        var (batch, seqLen, _, hidden) = ValidateGruSequence(input, h0, wIh, wHh, bIh, bHh);
        if (seqLen == 0)
        {
            finalHidden = h0 ?? new Tensor<T>(new[] { batch, hidden });
            return returnSequences ? new Tensor<T>(new[] { batch, 0, hidden }) : finalHidden;
        }

        Tensor<T> sequence;
        if (GraphMode.IsActive && GraphMode.Current is { } scope)
        {
            // One lazy node over the whole sequence; compiled training differentiates it by replaying the eager op
            // under a tape, which records the fused node below.
            scope.BindEngineIfUnset(this);
            var inputs = GruSequenceInputs(input, h0, wIh, wHh, bIh, bHh, out var present);
            sequence = scope.RecordVariadic(LazyNodeType.Custom, "GruSequenceForward", inputs,
                new[] { batch, seqLen, hidden },
                (eng, output) =>
                {
                    var (x, h, wi, wh, bi, bh) = UnpackGruSequenceInputs(inputs, present);
                    var eager = eng.GruSequenceForward(x, h, wi, wh, bi, bh, returnSequences: true, resetAfter: resetAfter);
                    DirectGpuTensorEngine.CopyResultInto(eng, eager, output);
                },
                backwardFn: BackwardFunctions<T>.ReplayUnderTape(eng =>
                {
                    var (x, h, wi, wh, bi, bh) = UnpackGruSequenceInputs(inputs, present);
                    return eng.GruSequenceForward(x, h, wi, wh, bi, bh, returnSequences: true, resetAfter: resetAfter);
                }));
        }
        else
        {
            sequence = GruSequenceRecorded(input, h0, wIh, wHh, bIh, bHh, batch, seqLen, hidden, resetAfter);
        }

        return GruSequenceOutputs(sequence, batch, seqLen, hidden, returnSequences, out finalHidden);
    }

    /// <summary>
    /// The op's outputs from the whole sequence: the last step and the final state are recorded views of it, so their
    /// gradients reach the sequence's node.
    /// </summary>
    private protected Tensor<T> GruSequenceOutputs<T>(Tensor<T> sequence, int batch, int seqLen, int hidden,
        bool returnSequences, out Tensor<T> finalHidden)
    {
        var last = Reshape(TensorNarrow(sequence, 1, seqLen - 1, 1), new[] { batch, hidden });
        finalHidden = last;
        return returnSequences ? sequence : last;
    }

    /// <summary>The whole sequence [B, T, H] on the host, recorded as one tape node whose backward is the fused BPTT.</summary>
    private protected Tensor<T> GruSequenceRecorded<T>(Tensor<T> input, Tensor<T>? h0, Tensor<T> wIh,
        Tensor<T> wHh, Tensor<T>? bIh, Tensor<T>? bHh, int batch, int seqLen, int hidden, bool resetAfter)
    {
        bool recording = DifferentiableOps.IsRecording<T>();
        if (typeof(T) == typeof(float))
        {
            var sequenceF = GruForwardFloat((Tensor<float>)(object)input, (Tensor<float>?)(object?)h0,
                (Tensor<float>)(object)wIh, (Tensor<float>)(object)wHh, (Tensor<float>?)(object?)bIh,
                (Tensor<float>?)(object?)bHh, batch, seqLen, hidden, resetAfter, recording, out var cacheF);
            var sequenceT = (Tensor<T>)(object)sequenceF;
            if (recording)
            {
                var floatInputs = GruSequenceInputs(input, h0, wIh, wHh, bIh, bHh, out var floatPresent);
                DifferentiableOps.RecordIfActive("GruSequenceForward", sequenceT, floatInputs, GruSequenceBackwardFloat<T>,
                    new object[] { cacheF!, floatPresent });
            }
            return sequenceT;
        }

        var sequence = GruForwardOnHost(input, h0, wIh, wHh, bIh, bHh, batch, seqLen, hidden, resetAfter, out var cache);
        if (recording)
        {
            var inputs = GruSequenceInputs(input, h0, wIh, wHh, bIh, bHh, out var present);
            DifferentiableOps.RecordIfActive("GruSequenceForward", sequence, inputs, GruSequenceBackwardOnHost<T>,
                new object[] { cache, present });
        }
        return sequence;
    }

    private protected static (int Batch, int SeqLen, int Input, int Hidden) ValidateGruSequence<T>(Tensor<T> input, Tensor<T>? h0,
        Tensor<T> wIh, Tensor<T> wHh, Tensor<T>? bIh, Tensor<T>? bHh)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (wIh is null) throw new ArgumentNullException(nameof(wIh));
        if (wHh is null) throw new ArgumentNullException(nameof(wHh));
        if (input.Rank != 3)
            throw new ArgumentException($"GruSequenceForward expects rank-3 input [B, seq, in]; got rank {input.Rank}.", nameof(input));
        if (wIh.Rank != 2 || wHh.Rank != 2) throw new ArgumentException("wIh and wHh must be rank-2.");
        int batch = input.Shape[0], seqLen = input.Shape[1], inFeatures = input.Shape[2];
        int gateRows = wIh.Shape[0];
        if (gateRows % 3 != 0 || gateRows == 0)
            throw new ArgumentException($"wIh first dim must be 3*hidden (gates r, z, n); got {gateRows}.", nameof(wIh));
        int hidden = gateRows / 3;
        if (wIh.Shape[1] != inFeatures)
            throw new ArgumentException($"wIh.Shape[1] ({wIh.Shape[1]}) must equal input feature count ({inFeatures}).", nameof(wIh));
        if (wHh.Shape[0] != gateRows || wHh.Shape[1] != hidden)
            throw new ArgumentException($"wHh must be [{gateRows}, {hidden}]; got [{wHh.Shape[0]}, {wHh.Shape[1]}].", nameof(wHh));
        if (h0 is not null && (h0.Rank != 2 || h0.Shape[0] != batch || h0.Shape[1] != hidden))
            throw new ArgumentException($"h0 must be [{batch}, {hidden}].", nameof(h0));
        if (bIh is not null && (bIh.Rank != 1 || bIh.Shape[0] != gateRows))
            throw new ArgumentException($"bIh must be [{gateRows}].", nameof(bIh));
        if (bHh is not null && (bHh.Rank != 1 || bHh.Shape[0] != gateRows))
            throw new ArgumentException($"bHh must be [{gateRows}].", nameof(bHh));
        return (batch, seqLen, inFeatures, hidden);
    }

    /// <summary>Which optional GRU inputs a recorded node carries, in the order input, h0, wIh, wHh, bIh, bHh.</summary>
    [Flags]
    private protected enum GruOptionalInputs { None = 0, InitialHidden = 1, InputBias = 2, RecurrentBias = 4 }

    private protected static Tensor<T>[] GruSequenceInputs<T>(Tensor<T> input, Tensor<T>? h0, Tensor<T> wIh, Tensor<T> wHh,
        Tensor<T>? bIh, Tensor<T>? bHh, out GruOptionalInputs present)
    {
        present = GruOptionalInputs.None;
        var list = new List<Tensor<T>> { input };
        if (h0 is not null) { present |= GruOptionalInputs.InitialHidden; list.Add(h0); }
        list.Add(wIh); list.Add(wHh);
        if (bIh is not null) { present |= GruOptionalInputs.InputBias; list.Add(bIh); }
        if (bHh is not null) { present |= GruOptionalInputs.RecurrentBias; list.Add(bHh); }
        return list.ToArray();
    }

    private protected static (Tensor<T> Input, Tensor<T>? H0, Tensor<T> WIh, Tensor<T> WHh, Tensor<T>? BIh, Tensor<T>? BHh)
        UnpackGruSequenceInputs<T>(Tensor<T>[] inputs, GruOptionalInputs present)
    {
        int k = 0;
        var input = inputs[k++];
        var h0 = (present & GruOptionalInputs.InitialHidden) != 0 ? inputs[k++] : null;
        var wIh = inputs[k++];
        var wHh = inputs[k++];
        var bIh = (present & GruOptionalInputs.InputBias) != 0 ? inputs[k++] : null;
        var bHh = (present & GruOptionalInputs.RecurrentBias) != 0 ? inputs[k++] : null;
        return (input, h0, wIh, wHh, bIh, bHh);
    }

    // ── The generic path, in double precision for any element type ─────────────────────────────────────────────────
    // Written as plain loops: it exists for exactness (double tensors, gradient checks), not speed; float takes the
    // SIMD path below.

    /// <summary>
    /// The generic path's saved activations, batch-major: allH [B, T + 1, H], gates [B, T, 3H] (r, z, n), ghn [B, T, H]
    /// (the candidate's recurrent sum with its bias), and with the reset gate before the recurrent product, rh [B, T, H]
    /// (r * h, the input of that product).
    /// </summary>
    private protected sealed class GruSequenceCache
    {
        internal double[] AllH = Array.Empty<double>();
        internal double[] Gates = Array.Empty<double>();
        internal double[] Ghn = Array.Empty<double>();
        internal double[] Rh = Array.Empty<double>();
        internal bool ResetAfter;
        internal int Batch, SeqLen, Input, Hidden;
    }

    private static double[] ToDoubles<T>(Tensor<T> t)
    {
        var d = new double[t.Length];
        using var lease = t.Lease();
        var span = lease.Span;
        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < d.Length; i++) d[i] = Unsafe.Add(ref src, i);
            return d;
        }
        if (typeof(T) == typeof(float))
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < d.Length; i++) d[i] = Unsafe.Add(ref src, i);
            return d;
        }
        var ops = MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < span.Length; i++) d[i] = ops.ToDouble(span[i]);
        return d;
    }

    private static Tensor<T> FromDoubles<T>(double[] d, int[] shape)
    {
        if (typeof(T) == typeof(double))
        {
            return (Tensor<T>)(object)new Tensor<double>(d, shape);
        }
        if (typeof(T) == typeof(float))
        {
            var f = new float[d.Length];
            for (int i = 0; i < d.Length; i++) f[i] = (float)d[i];
            return (Tensor<T>)(object)new Tensor<float>(f, shape);
        }
        var ops = MathHelper.GetNumericOperations<T>();
        var a = new T[d.Length];
        for (int i = 0; i < d.Length; i++) a[i] = ops.FromDouble(d[i]);
        return new Tensor<T>(a, shape);
    }

    private static Tensor<T> GruForwardOnHost<T>(Tensor<T> input, Tensor<T>? h0, Tensor<T> wIh, Tensor<T> wHh,
        Tensor<T>? bIh, Tensor<T>? bHh, int batch, int seqLen, int hidden, bool resetAfter, out GruSequenceCache cache)
    {
        int inFeatures = input.Shape[2], g3 = 3 * hidden;
        var x = ToDoubles(input);
        var wi = ToDoubles(wIh);
        var wh = ToDoubles(wHh);
        var bi = bIh is null ? new double[g3] : ToDoubles(bIh);
        var bh = bHh is null ? new double[g3] : ToDoubles(bHh);
        var h0v = h0 is null ? new double[batch * hidden] : ToDoubles(h0);
        var allH = new double[batch * (seqLen + 1) * hidden];
        var gates = new double[batch * seqLen * g3];
        var ghn = new double[batch * seqLen * hidden];
        var rh = resetAfter ? Array.Empty<double>() : new double[batch * seqLen * hidden];
        var y = new double[batch * seqLen * hidden];
        var sums = new double[g3];
        var rhStep = new double[hidden];
        for (int b = 0; b < batch; b++)
        {
            Array.Copy(h0v, b * hidden, allH, b * (seqLen + 1) * hidden, hidden);
            for (int t = 0; t < seqLen; t++)
            {
                int prev = (b * (seqLen + 1) + t) * hidden, step = b * seqLen + t;
                // Input-side sums with their bias, and the r and z recurrent sums with theirs.
                for (int row = 0; row < g3; row++)
                {
                    double s = bi[row];
                    for (int i = 0; i < inFeatures; i++) s += wi[row * inFeatures + i] * x[step * inFeatures + i];
                    sums[row] = s;
                }
                for (int j = 0; j < hidden; j++)
                {
                    double rs = bh[j], zs = bh[hidden + j];
                    for (int k = 0; k < hidden; k++)
                    {
                        rs += wh[j * hidden + k] * allH[prev + k];
                        zs += wh[(hidden + j) * hidden + k] * allH[prev + k];
                    }
                    gates[step * g3 + j] = Sigmoid(sums[j] + rs);
                    gates[step * g3 + hidden + j] = Sigmoid(sums[hidden + j] + zs);
                }
                if (!resetAfter)
                    for (int k = 0; k < hidden; k++)
                    {
                        rhStep[k] = gates[step * g3 + k] * allH[prev + k];
                        rh[step * hidden + k] = rhStep[k];
                    }
                for (int j = 0; j < hidden; j++)
                {
                    // The candidate's recurrent sum: Whn h + bhn (r applied after), or Whn (r * h) + bhn (r before).
                    double hn = bh[2 * hidden + j];
                    for (int k = 0; k < hidden; k++)
                        hn += wh[(2 * hidden + j) * hidden + k] * (resetAfter ? allH[prev + k] : rhStep[k]);
                    double r = gates[step * g3 + j], z = gates[step * g3 + hidden + j];
                    double n = Math.Tanh(sums[2 * hidden + j] + (resetAfter ? r * hn : hn));
                    double hv = (1 - z) * n + z * allH[prev + j];
                    gates[step * g3 + 2 * hidden + j] = n;
                    ghn[step * hidden + j] = hn;
                    y[step * hidden + j] = hv;
                    allH[prev + hidden + j] = hv;
                }
            }
        }

        cache = new GruSequenceCache
        {
            AllH = allH, Gates = gates, Ghn = ghn, Rh = rh, ResetAfter = resetAfter,
            Batch = batch, SeqLen = seqLen, Input = inFeatures, Hidden = hidden,
        };
        return FromDoubles<T>(y, new[] { batch, seqLen, hidden });
    }

    private static double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));

    // Backpropagation through time (BatchExecutionCudaKernels.GruSource has the same equations on the device).
    // dgi / dgh [B, T, 3H] are the gradients of the input-side and recurrent-side pre-activation sums.
    private static void GruSequenceBackwardOnHost<T>(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var c = (GruSequenceCache)savedState[0];
        var present = (GruOptionalInputs)savedState[1];
        var (input, h0, wIh, wHh, bIh, bHh) = UnpackGruSequenceInputs(inputs, present);
        // Under create-graph the gradient must itself be differentiable: differentiate the recurrence written as
        // recorded ops.
        if (BackwardFunctions<T>.CreatesGraph && GruSequenceBackwardOnHostCreateGraph<T>(gradOutput, inputs, engine, grads, input, h0, wIh, wHh, bIh, bHh, c))
            return;
        int batch = c.Batch, seqLen = c.SeqLen, hidden = c.Hidden, inFeatures = c.Input, g3 = 3 * hidden;
        var gy = ToDoubles(gradOutput);
        var x = ToDoubles(input);
        var wi = ToDoubles(wIh);
        var wh = ToDoubles(wHh);
        var dgi = new double[batch * seqLen * g3];
        var dgh = new double[batch * seqLen * g3];
        var dh0 = new double[batch * hidden];
        var dh = new double[hidden];
        var drh = new double[hidden];
        var dhNext = new double[hidden];
        for (int b = 0; b < batch; b++)
        {
            Array.Clear(dh, 0, hidden);
            for (int t = seqLen - 1; t >= 0; t--)
            {
                int step = b * seqLen + t, prev = (b * (seqLen + 1) + t) * hidden, g = step * g3;
                for (int j = 0; j < hidden; j++)
                {
                    double r = c.Gates[g + j], z = c.Gates[g + hidden + j], n = c.Gates[g + 2 * hidden + j];
                    double hp = c.AllH[prev + j];
                    double dhv = gy[step * hidden + j] + dh[j];
                    double dnp = dhv * (1 - z) * (1 - n * n);
                    double dzp = dhv * (hp - n) * z * (1 - z);
                    dgi[g + hidden + j] = dzp; dgh[g + hidden + j] = dzp;
                    dgi[g + 2 * hidden + j] = dnp;
                    if (c.ResetAfter)
                    {
                        double drp = dnp * c.Ghn[step * hidden + j] * r * (1 - r);
                        dgi[g + j] = drp; dgh[g + j] = drp;
                        dgh[g + 2 * hidden + j] = dnp * r;
                    }
                    else
                    {
                        dgh[g + 2 * hidden + j] = dnp;
                    }
                    dhNext[j] = dhv * z;
                }
                if (!c.ResetAfter)
                {
                    // d(r * h) = Whn^T dn, then r's gradient and the path through r * h into h.
                    for (int k = 0; k < hidden; k++)
                    {
                        double s = 0;
                        for (int j = 0; j < hidden; j++) s += dgh[g + 2 * hidden + j] * wh[(2 * hidden + j) * hidden + k];
                        drh[k] = s;
                    }
                    for (int k = 0; k < hidden; k++)
                    {
                        double r = c.Gates[g + k];
                        double drp = drh[k] * c.AllH[prev + k] * r * (1 - r);
                        dgi[g + k] = drp; dgh[g + k] = drp;
                        dhNext[k] += drh[k] * r;
                    }
                }
                // The rows whose recurrent input is h itself: all three with r after, r and z with r before.
                int hRows = c.ResetAfter ? g3 : 2 * hidden;
                for (int k = 0; k < hidden; k++)
                {
                    double s = 0;
                    for (int row = 0; row < hRows; row++) s += dgh[g + row] * wh[row * hidden + k];
                    dh[k] = dhNext[k] + s;
                }
            }
            Array.Copy(dh, 0, dh0, b * hidden, hidden);
        }

        var gx = new double[batch * seqLen * inFeatures];
        var gwi = new double[g3 * inFeatures];
        var gwh = new double[g3 * hidden];
        var gbi = new double[g3];
        var gbh = new double[g3];
        for (int step = 0; step < batch * seqLen; step++)
        {
            int b = step / seqLen, t = step % seqLen, prev = (b * (seqLen + 1) + t) * hidden;
            for (int row = 0; row < g3; row++)
            {
                double gI = dgi[step * g3 + row], gH = dgh[step * g3 + row];
                gbi[row] += gI; gbh[row] += gH;
                for (int i = 0; i < inFeatures; i++)
                {
                    gx[step * inFeatures + i] += gI * wi[row * inFeatures + i];
                    gwi[row * inFeatures + i] += gI * x[step * inFeatures + i];
                }
                bool fromRh = !c.ResetAfter && row >= 2 * hidden;
                for (int k = 0; k < hidden; k++)
                    gwh[row * hidden + k] += gH * (fromRh ? c.Rh[step * hidden + k] : c.AllH[prev + k]);
            }
        }

        if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, FromDoubles<T>(gx, new[] { batch, seqLen, inFeatures }), engine);
        if (h0 is not null) DifferentiableOps.AccumulateGrad(grads, h0, FromDoubles<T>(dh0, new[] { batch, hidden }), engine);
        if (DifferentiableOps.IsGradientRequired(wIh)) DifferentiableOps.AccumulateGrad(grads, wIh, FromDoubles<T>(gwi, new[] { g3, inFeatures }), engine);
        if (DifferentiableOps.IsGradientRequired(wHh)) DifferentiableOps.AccumulateGrad(grads, wHh, FromDoubles<T>(gwh, new[] { g3, hidden }), engine);
        if (bIh is not null) DifferentiableOps.AccumulateGrad(grads, bIh, FromDoubles<T>(gbi, new[] { g3 }), engine);
        if (bHh is not null) DifferentiableOps.AccumulateGrad(grads, bHh, FromDoubles<T>(gbh, new[] { g3 }), engine);
    }

    // The create-graph path of GruSequenceBackwardOnHost, kept out of it so its first-order path allocates no closure.
    private static bool GruSequenceBackwardOnHostCreateGraph<T>(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> input,
            Tensor<T>? h0,
            Tensor<T> wIh,
            Tensor<T> wHh,
            Tensor<T>? bIh,
            Tensor<T>? bHh,
            GruSequenceCache c)
        => BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => GruSequenceComposite(e, input, h0, wIh, wHh, bIh, bHh, c.ResetAfter));

    // ── The float path: SIMD GEMMs over time-major caches, batch chunks in parallel ────────────────────────────────

    /// <summary>The float path's saved activations, time-major so each step's rows are contiguous for the GEMMs:
    /// allH [(T + 1), B, H], gates [T, B, 3H] (r, z, n), ghn [T, B, H], with the reset gate before the recurrent
    /// product rh [T, B, H], and the input [T, B, In].</summary>
    private protected sealed class GruSequenceCacheFloat
    {
        internal float[] AllH = Array.Empty<float>();
        internal float[] Gates = Array.Empty<float>();
        internal float[] Ghn = Array.Empty<float>();
        internal float[] Rh = Array.Empty<float>();
        internal float[] InputTimeMajor = Array.Empty<float>();
        internal bool ResetAfter;
        internal int Batch, SeqLen, Input, Hidden;
    }

    // One GEMM for every step's input sums [T * B, 3H]; per step, one recurrent GEMM on the contiguous previous state
    // (the three gates with r after, r and z with r before, then a second one for the candidate on r * h).
    private static Tensor<float> GruForwardFloat(Tensor<float> input, Tensor<float>? h0, Tensor<float> wIh,
        Tensor<float> wHh, Tensor<float>? bIh, Tensor<float>? bHh, int batch, int seqLen, int hidden, bool resetAfter,
        bool keepCache, out GruSequenceCacheFloat? cache)
    {
        int inFeatures = input.Shape[2], g3 = 3 * hidden, rows = seqLen * batch;
        // Without a tape nothing outlives the call but the output: the scratch (about 11 MB at B=128, T=32, H=64) comes
        // from the pool instead of fresh, zeroed large-object allocations, which cost more than the recurrence itself.
        // A taped call keeps its arrays as the backward's cache.
        var pool = ArrayPool<float>.Shared;
        var rented = keepCache ? null : new List<float[]>(6);
        float[] Scratch(int length)
        {
            if (rented is null) return new float[length];
            var array = pool.Rent(length);
            rented.Add(array);
            return array;
        }
        float[]? rentedWihT = null;
        float[]? rentedWhT = null;
        float[]? rentedWnT = null;
        float[]? rentedBi = null;
        float[]? rentedBh = null;
        float[]? rentedWih = null;
        float[]? rentedWhh = null;
        try
        {
        var xt = Scratch(rows * inFeatures);
        using (var xLease = input.Lease())
        {
            var xSpan = xLease.Span;
            for (int b = 0; b < batch; b++)
                for (int t = 0; t < seqLen; t++)
                    xSpan.Slice((b * seqLen + t) * inFeatures, inFeatures).CopyTo(xt.AsSpan((t * batch + b) * inFeatures, inFeatures));
        }

        // The weights and biases are borrowed through read leases held to the end of this block, past the last worker
        // and GEMM that reads them: a lease keeps the tensor alive instead of marking its array escaped, so a large
        // tracked array stays recyclable once the caller drops it. A strided view leases a logical-order copy.
        using var wihLease = wIh.LeaseReadRealized();
        using var whhLease = wHh.LeaseReadRealized();
        using var biLease = bIh is not null ? bIh.LeaseReadRealized() : default;
        using var bhLease = bHh is not null ? bHh.LeaseReadRealized() : default;

        float[] wihArr;
        int wihOff;
        float[]? wihBacking = ReadOnlyKernelArray.Backing(wihLease.Memory, out int wihBase);
        if (wihBacking is not null)
        {
            wihArr = wihBacking;
            wihOff = wihBase;
        }
        else
        {
            rentedWih = pool.Rent(g3 * inFeatures);
            wihLease.Memory.Span.CopyTo(rentedWih);
            wihArr = rentedWih;
            wihOff = 0;
        }
        rentedWihT = pool.Rent(inFeatures * g3);
        Simd.SimdGemm.Transpose(wihArr, wihOff, inFeatures, rentedWihT, 0, g3, g3, inFeatures);

        float[] whh;
        int whhOff;
        float[]? whhBacking = ReadOnlyKernelArray.Backing(whhLease.Memory, out int whhBase);
        if (whhBacking is not null)
        {
            whh = whhBacking;
            whhOff = whhBase;
        }
        else
        {
            rentedWhh = pool.Rent(g3 * hidden);
            whhLease.Memory.Span.CopyTo(rentedWhh);
            whh = rentedWhh;
            whhOff = 0;
        }

        // h's recurrent weights transposed to [H, hRows], and with r before, the candidate's to [H, H].
        int hRows = resetAfter ? g3 : 2 * hidden;
        rentedWhT = pool.Rent(hidden * hRows);
        Simd.SimdGemm.Transpose(whh, whhOff, hidden, rentedWhT, 0, hRows, hRows, hidden);
        float[] wnT = Array.Empty<float>();
        if (!resetAfter)
        {
            rentedWnT = pool.Rent(hidden * hidden);
            Simd.SimdGemm.Transpose(whh, whhOff + 2 * hidden * hidden, hidden, rentedWnT, 0, hidden, hidden, hidden);
            wnT = rentedWnT;
        }
        var gi = Scratch(rows * g3);
        Simd.SimdGemm.Sgemm(xt, inFeatures, false, rentedWihT, g3, false, gi, rows, inFeatures, g3);

        float[] bi;
        if (bIh is not null)
        {
            float[]? biBacking = ReadOnlyKernelArray.Backing(biLease.Memory, out int biBase);
            if (biBacking is not null && biBase == 0) bi = biBacking;
            else { rentedBi = pool.Rent(g3); biLease.Memory.Span.CopyTo(rentedBi); bi = rentedBi; }
        }
        else
        {
            rentedBi = pool.Rent(g3);
            Array.Clear(rentedBi, 0, g3);
            bi = rentedBi;
        }

        float[] bh;
        if (bHh is not null)
        {
            float[]? bhBacking = ReadOnlyKernelArray.Backing(bhLease.Memory, out int bhBase);
            if (bhBacking is not null && bhBase == 0) bh = bhBacking;
            else { rentedBh = pool.Rent(g3); bhLease.Memory.Span.CopyTo(rentedBh); bh = rentedBh; }
        }
        else
        {
            rentedBh = pool.Rent(g3);
            Array.Clear(rentedBh, 0, g3);
            bh = rentedBh;
        }

        var allH = Scratch((seqLen + 1) * batch * hidden);
        if (h0 is not null)
        {
            using var h0Lease = h0.Lease();
            h0Lease.Span.CopyTo(allH.AsSpan(0, batch * hidden));
        }
        else Array.Clear(allH, 0, batch * hidden);   // a rented array is not zeroed
        var gates = Scratch(rows * g3);
        var ghn = Scratch(rows * hidden);
        var rh = resetAfter ? Array.Empty<float>() : Scratch(rows * hidden);
        var y = new float[batch * seqLen * hidden];
        float[] whTLocal = rentedWhT;
        // Batch rows never interact, so each chunk of them runs the whole recurrence on its own thread.
        ForEachBatchChunk(batch, hidden, (b0, b1) =>
        {
            int chunk = b1 - b0;
            var gh = pool.Rent(chunk * hRows);
            var gn = resetAfter ? Array.Empty<float>() : pool.Rent(chunk * hidden);
            try
            {
                for (int t = 0; t < seqLen; t++)
                {
                    Simd.SimdGemm.SgemmSequential(allH.AsSpan((t * batch + b0) * hidden, chunk * hidden), whTLocal.AsSpan(0, hidden * hRows), gh.AsSpan(0, chunk * hRows), chunk, hidden, hRows);
                    if (!resetAfter)
                    {
                        for (int b = b0; b < b1; b++)
                        {
                            int iRow = (t * batch + b) * g3, hRow = (b - b0) * hRows, prev = (t * batch + b) * hidden;
                            GruResetRow(gi, iRow, bi, gh, hRow, bh, allH, prev, gates, rh, hidden);
                        }
                        Simd.SimdGemm.SgemmSequential(rh.AsSpan((t * batch + b0) * hidden, chunk * hidden), wnT.AsSpan(0, hidden * hidden), gn.AsSpan(0, chunk * hidden), chunk, hidden, hidden);
                    }
                    for (int b = b0; b < b1; b++)
                    {
                        int iRow = (t * batch + b) * g3, hRow = (b - b0) * hRows, prev = (t * batch + b) * hidden;
                        int next = ((t + 1) * batch + b) * hidden, outRow = (b * seqLen + t) * hidden;
                        GruCellRow(gi, iRow, bi, gh, hRow, bh, resetAfter ? gh : gn, resetAfter ? hRow + 2 * hidden : (b - b0) * hidden,
                            resetAfter, allH, prev, next, gates, ghn, y, outRow, hidden);
                    }
                }
            }
            finally
            {
                pool.Return(gh);
                if (!resetAfter) pool.Return(gn);
            }
        });

        cache = keepCache
            ? new GruSequenceCacheFloat
            {
                AllH = allH, Gates = gates, Ghn = ghn, Rh = rh, InputTimeMajor = xt, ResetAfter = resetAfter,
                Batch = batch, SeqLen = seqLen, Input = inFeatures, Hidden = hidden,
            }
            : null;
        return new Tensor<float>(y, new[] { batch, seqLen, hidden });
        }
        finally
        {
            if (rentedWihT is not null) pool.Return(rentedWihT);
            if (rentedWhT is not null) pool.Return(rentedWhT);
            if (rentedWnT is not null) pool.Return(rentedWnT);
            if (rentedBi is not null) pool.Return(rentedBi);
            if (rentedBh is not null) pool.Return(rentedBh);
            if (rentedWih is not null) pool.Return(rentedWih);
            if (rentedWhh is not null) pool.Return(rentedWhh);
            if (rented is not null)
                foreach (var array in rented) pool.Return(array);
        }
    }

    // r = sigmoid(input sum + recurrent sum) for one row, and r * h for the candidate's recurrent product (the reset-before
    // form); eight units at a time in AVX registers where available, as the LSTM path computes its gates.
    private static unsafe void GruResetRow(float[] gi, int iRow, [ReadOnlyOperand] float[] bi, float[] gh, int hRow, [ReadOnlyOperand] float[] bh,
        float[] allH, int prev, float[] gates, float[] rh, int hidden)
    {
        int j = 0;
#if NET5_0_OR_GREATER
        if (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported)
        {
            fixed (float* giP = gi) fixed (float* biP = bi) fixed (float* ghP = gh) fixed (float* bhP = bh)
            fixed (float* hP = allH) fixed (float* gP = gates) fixed (float* rhP = rh)
            {
                for (; j + 8 <= hidden; j += 8)
                {
                    var s = System.Runtime.Intrinsics.X86.Avx.Add(
                        System.Runtime.Intrinsics.X86.Avx.Add(System.Runtime.Intrinsics.X86.Avx.LoadVector256(giP + iRow + j), System.Runtime.Intrinsics.X86.Avx.LoadVector256(biP + j)),
                        System.Runtime.Intrinsics.X86.Avx.Add(System.Runtime.Intrinsics.X86.Avx.LoadVector256(ghP + hRow + j), System.Runtime.Intrinsics.X86.Avx.LoadVector256(bhP + j)));
                    var r = Simd.SimdKernels.FastSigmoid256(s);
                    System.Runtime.Intrinsics.X86.Avx.Store(gP + iRow + j, r);
                    System.Runtime.Intrinsics.X86.Avx.Store(rhP + prev + j,
                        System.Runtime.Intrinsics.X86.Avx.Multiply(r, System.Runtime.Intrinsics.X86.Avx.LoadVector256(hP + prev + j)));
                }
            }
        }
#endif
        for (; j < hidden; j++)
        {
            float r = 1f / (1f + MathF.Exp(-(gi[iRow + j] + bi[j] + gh[hRow + j] + bh[j])));
            gates[iRow + j] = r;
            rh[prev + j] = r * allH[prev + j];
        }
    }

    // One row of the cell: r (reset-after form; the reset-before form already stored it), z, the candidate n from its
    // recurrent sum hnSrc[hnRow + j] + bhn, and h' = (1 - z) n + z h; eight units at a time in AVX registers where available.
    private static unsafe void GruCellRow(float[] gi, int iRow, [ReadOnlyOperand] float[] bi, float[] gh, int hRow, [ReadOnlyOperand] float[] bh, float[] hnSrc,
        int hnRow, bool resetAfter, float[] allH, int prev, int next, float[] gates, float[] ghn, float[] y, int outRow, int hidden)
    {
        int j = 0;
        int h2 = 2 * hidden;
#if NET5_0_OR_GREATER
        if (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported)
        {
            fixed (float* giP = gi) fixed (float* biP = bi) fixed (float* ghP = gh) fixed (float* bhP = bh)
            fixed (float* hnP = hnSrc) fixed (float* hP = allH) fixed (float* gP = gates) fixed (float* ghnP = ghn)
            fixed (float* yP = y)
            {
                for (; j + 8 <= hidden; j += 8)
                {
                    System.Runtime.Intrinsics.Vector256<float> Sum([ReadOnlyOperand] float* a, int ai, [ReadOnlyOperand] float* b, int bi2)
                        => System.Runtime.Intrinsics.X86.Avx.Add(System.Runtime.Intrinsics.X86.Avx.LoadVector256(a + ai), System.Runtime.Intrinsics.X86.Avx.LoadVector256(b + bi2));
                    var r = resetAfter
                        ? Simd.SimdKernels.FastSigmoid256(System.Runtime.Intrinsics.X86.Avx.Add(Sum(giP, iRow + j, biP, j), Sum(ghP, hRow + j, bhP, j)))
                        : System.Runtime.Intrinsics.X86.Avx.LoadVector256(gP + iRow + j);
                    var z = Simd.SimdKernels.FastSigmoid256(System.Runtime.Intrinsics.X86.Avx.Add(
                        Sum(giP, iRow + hidden + j, biP, hidden + j), Sum(ghP, hRow + hidden + j, bhP, hidden + j)));
                    var hn = Sum(hnP, hnRow + j, bhP, h2 + j);
                    var nIn = Sum(giP, iRow + h2 + j, biP, h2 + j);
                    var n = Simd.SimdKernels.FastTanh256(resetAfter
                        ? System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(r, hn, nIn)
                        : System.Runtime.Intrinsics.X86.Avx.Add(nIn, hn));
                    var hp = System.Runtime.Intrinsics.X86.Avx.LoadVector256(hP + prev + j);
                    // (1 - z) n + z h = n + z (h - n)
                    var hv = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(z, System.Runtime.Intrinsics.X86.Avx.Subtract(hp, n), n);
                    System.Runtime.Intrinsics.X86.Avx.Store(gP + iRow + j, r);
                    System.Runtime.Intrinsics.X86.Avx.Store(gP + iRow + hidden + j, z);
                    System.Runtime.Intrinsics.X86.Avx.Store(gP + iRow + h2 + j, n);
                    System.Runtime.Intrinsics.X86.Avx.Store(ghnP + prev + j, hn);
                    System.Runtime.Intrinsics.X86.Avx.Store(hP + next + j, hv);
                    System.Runtime.Intrinsics.X86.Avx.Store(yP + outRow + j, hv);
                }
            }
        }
#endif
        for (; j < hidden; j++)
        {
            float r = resetAfter
                ? 1f / (1f + MathF.Exp(-(gi[iRow + j] + bi[j] + gh[hRow + j] + bh[j])))
                : gates[iRow + j];
            float z = 1f / (1f + MathF.Exp(-(gi[iRow + hidden + j] + bi[hidden + j] + gh[hRow + hidden + j] + bh[hidden + j])));
            float hn = hnSrc[hnRow + j] + bh[h2 + j];
            float n = MathF.Tanh(gi[iRow + h2 + j] + bi[h2 + j] + (resetAfter ? r * hn : hn));
            float hv = (1f - z) * n + z * allH[prev + j];
            gates[iRow + j] = r; gates[iRow + hidden + j] = z; gates[iRow + h2 + j] = n;
            ghn[prev + j] = hn;
            allH[next + j] = hv;
            y[outRow + j] = hv;
        }
    }

    // The float BPTT: per step the gate gradients and the recurrent GEMMs into dh, then three GEMMs over all steps for
    // the input and weight gradients (four with r before: the candidate's recurrent weights take r * h).
    private static void GruSequenceBackwardFloat<T>(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var cache = (GruSequenceCacheFloat)savedState[0];
        var present = (GruOptionalInputs)savedState[1];
        var (input, h0, wIh, wHh, bIh, bHh) = UnpackGruSequenceInputs(inputs, present);
        if (BackwardFunctions<T>.CreatesGraph && GruSequenceBackwardFloatCreateGraph<T>(gradOutput, inputs, engine, grads, input, h0, wIh, wHh, bIh, bHh, cache))
            return;
        int batch = cache.Batch, seqLen = cache.SeqLen, hidden = cache.Hidden, inFeatures = cache.Input;
        int g3 = 3 * hidden, rows = seqLen * batch;
        bool resetAfter = cache.ResetAfter;
        int hRows = resetAfter ? g3 : 2 * hidden;
        var pool = ArrayPool<float>.Shared;
        float[]? rentedGy = null;
        float[]? rentedWhh = null;
        float[]? rentedWih = null;
        var gyTensor = (Tensor<float>)(object)gradOutput;
        var whhTensor = (Tensor<float>)(object)wHh;
        var wihTensor = (Tensor<float>)(object)wIh;
        // dgi / dgh and the time-major input gradient are this call's scratch: pooled, as every element is written before
        // it is read. The gradients handed to the tape are fresh arrays.
        var dgi = pool.Rent(rows * g3);
        var dgh = pool.Rent(rows * g3);
        var gxTimeMajor = pool.Rent(rows * inFeatures);
        try
        {
        // Borrowed through read leases held to the end of this block, past the last worker and GEMM that reads them, so
        // the tracked arrays are not marked escaped and stay recyclable. A strided view leases a logical-order copy.
        using var gyLease = gyTensor.LeaseReadRealized();
        using var whhLease = whhTensor.LeaseReadRealized();
        using var wihLease = wihTensor.LeaseReadRealized();

        float[] gy;
        float[]? gyBacking = ReadOnlyKernelArray.Backing(gyLease.Memory, out int gyBase);
        if (gyBacking is not null && gyBase == 0) gy = gyBacking;
        else { rentedGy = pool.Rent(rows * hidden); gyLease.Memory.Span.CopyTo(rentedGy); gy = rentedGy; }

        float[] whh;
        float[]? whhBacking = ReadOnlyKernelArray.Backing(whhLease.Memory, out int whhBase);
        if (whhBacking is not null && whhBase == 0) whh = whhBacking;
        else { rentedWhh = pool.Rent(g3 * hidden); whhLease.Memory.Span.CopyTo(rentedWhh); whh = rentedWhh; }

        float[] wih;
        float[]? wihBacking = ReadOnlyKernelArray.Backing(wihLease.Memory, out int wihBase);
        if (wihBacking is not null && wihBase == 0) wih = wihBacking;
        else { rentedWih = pool.Rent(g3 * inFeatures); wihLease.Memory.Span.CopyTo(rentedWih); wih = rentedWih; }

        var dh = new float[batch * hidden];
        ForEachBatchChunk(batch, hidden, (b0, b1) =>
        {
            int chunk = b1 - b0;
            var rec = pool.Rent(chunk * hidden);
            // The gradients of the sums whose recurrent input is h, contiguous per row for the GEMM into dh.
            var hSums = pool.Rent(chunk * hRows);
            var dn = resetAfter ? Array.Empty<float>() : pool.Rent(chunk * hidden);
            var drh = resetAfter ? Array.Empty<float>() : pool.Rent(chunk * hidden);
            try
            {
                for (int t = seqLen - 1; t >= 0; t--)
                {
                    for (int b = b0; b < b1; b++)
                    {
                        int gRow = (t * batch + b) * g3, sRow = (t * batch + b) * hidden, c = (b - b0);
                        GruBackwardRow(cache.Gates, gRow, cache.AllH, cache.Ghn, sRow, gy, (b * seqLen + t) * hidden, dh, b * hidden,
                            dgi, dgh, hSums, c * hRows, dn, c * hidden, hidden, resetAfter);
                    }
                    if (!resetAfter)
                    {
                        // d(r * h) = dn Whn ([chunk, H] x [H, H]: Whn is rows 2H..3H of wHh), then r's gradient.
                        Simd.SimdGemm.SgemmSequential(dn.AsSpan(0, chunk * hidden), whh.AsSpan(2 * hidden * hidden, hidden * hidden), drh.AsSpan(0, chunk * hidden), chunk, hidden, hidden);
                        for (int b = b0; b < b1; b++)
                        {
                            int gRow = (t * batch + b) * g3, sRow = (t * batch + b) * hidden, c = (b - b0);
                            for (int k = 0; k < hidden; k++)
                            {
                                float r = cache.Gates[gRow + k];
                                float d = drh[c * hidden + k];
                                float drp = d * cache.AllH[sRow + k] * r * (1f - r);
                                dgi[gRow + k] = drp; dgh[gRow + k] = drp; hSums[c * hRows + k] = drp;
                                dh[b * hidden + k] += d * r;
                            }
                        }
                    }
                    Simd.SimdGemm.SgemmSequential(hSums.AsSpan(0, chunk * hRows), whh.AsSpan(0, hRows * hidden), rec.AsSpan(0, chunk * hidden), chunk, hRows, hidden);
                    AddInto(dh, b0 * hidden, rec, chunk * hidden);
                }
            }
            finally
            {
                pool.Return(rec);
                pool.Return(hSums);
                if (!resetAfter)
                {
                    pool.Return(dn);
                    pool.Return(drh);
                }
            }
        });

        Simd.SimdGemm.Sgemm(dgi, g3, false, wih, inFeatures, false, gxTimeMajor, rows, g3, inFeatures);
        var gx = new float[batch * seqLen * inFeatures];
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < seqLen; t++)
                Array.Copy(gxTimeMajor, (t * batch + b) * inFeatures, gx, (b * seqLen + t) * inFeatures, inFeatures);
        var gwih = new float[g3 * inFeatures];
        Simd.SimdGemm.Sgemm(dgi, g3, true, cache.InputTimeMajor, inFeatures, false, gwih, g3, rows, inFeatures);
        var gwhh = new float[g3 * hidden];
        // Rows whose recurrent input is h take h_{t-1}; with r before, the candidate's rows take r * h_{t-1}.
        Simd.SimdGemm.Sgemm(dgh, g3, true, cache.AllH.AsSpan(0, rows * hidden), hidden, false,
            gwhh.AsSpan(0, hRows * hidden), hRows, rows, hidden);
        if (!resetAfter)
            Simd.SimdGemm.Sgemm(dgh.AsSpan(2 * hidden), g3, true, cache.Rh, hidden, false,
                gwhh.AsSpan(2 * hidden * hidden, hidden * hidden), hidden, rows, hidden);

        Tensor<T> Wrap(float[] data, params int[] shape) => (Tensor<T>)(object)new Tensor<float>(data, shape);
        if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, Wrap(gx, batch, seqLen, inFeatures), engine);
        if (h0 is not null) DifferentiableOps.AccumulateGrad(grads, h0, Wrap(dh, batch, hidden), engine);
        if (DifferentiableOps.IsGradientRequired(wIh)) DifferentiableOps.AccumulateGrad(grads, wIh, Wrap(gwih, g3, inFeatures), engine);
        if (DifferentiableOps.IsGradientRequired(wHh)) DifferentiableOps.AccumulateGrad(grads, wHh, Wrap(gwhh, g3, hidden), engine);
        if (bIh is not null || bHh is not null)
        {
            var sbi = new float[g3];
            var sbh = new float[g3];
            for (int r = 0; r < rows; r++)
            {
                AddInto(sbi, 0, dgi.AsSpan(r * g3, g3), g3);
                AddInto(sbh, 0, dgh.AsSpan(r * g3, g3), g3);
            }
            if (bIh is not null) DifferentiableOps.AccumulateGrad(grads, bIh, Wrap(sbi, g3), engine);
            if (bHh is not null) DifferentiableOps.AccumulateGrad(grads, bHh, Wrap(sbh, g3), engine);
        }
        }
        finally
        {
            if (rentedGy is not null) pool.Return(rentedGy);
            if (rentedWhh is not null) pool.Return(rentedWhh);
            if (rentedWih is not null) pool.Return(rentedWih);
            pool.Return(dgi);
            pool.Return(dgh);
            pool.Return(gxTimeMajor);
        }
    }

    // The create-graph path of GruSequenceBackwardFloat, kept out of it so its first-order path allocates no closure.
    private static bool GruSequenceBackwardFloatCreateGraph<T>(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> input,
            Tensor<T>? h0,
            Tensor<T> wIh,
            Tensor<T> wHh,
            Tensor<T>? bIh,
            Tensor<T>? bHh,
            GruSequenceCacheFloat cache)
        => BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => GruSequenceComposite(e, input, h0, wIh, wHh, bIh, bHh, cache.ResetAfter));

    /// <summary>
    /// One row of the GRU backward's gate gradients (see <see cref="GruSequenceBackwardFloat{T}"/>), SIMD-wide: each
    /// element's arithmetic is the scalar form's, in the same order, so the results are unchanged. dh enters as the
    /// row's carried gradient and leaves as its direct term dhv * z.
    /// </summary>
    private static void GruBackwardRow(float[] gates, int gRow, float[] allH, float[] ghn, int sRow, [ReadOnlyOperand] float[] gy, int yRow,
        float[] dh, int dhRow, float[] dgi, float[] dgh, float[] hSums, int hRow, float[] dn, int dnRow, int hidden, bool resetAfter)
    {
        int j = 0;
        int width = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated)
        {
            var one = System.Numerics.Vector<float>.One;
            for (; j <= hidden - width; j += width)
            {
                var r = new System.Numerics.Vector<float>(gates, gRow + j);
                var z = new System.Numerics.Vector<float>(gates, gRow + hidden + j);
                var n = new System.Numerics.Vector<float>(gates, gRow + 2 * hidden + j);
                var hp = new System.Numerics.Vector<float>(allH, sRow + j);
                var dhv = new System.Numerics.Vector<float>(gy, yRow + j) + new System.Numerics.Vector<float>(dh, dhRow + j);
                var dnp = dhv * (one - z) * (one - n * n);
                var dzp = dhv * (hp - n) * z * (one - z);
                dzp.CopyTo(dgi, gRow + hidden + j); dzp.CopyTo(dgh, gRow + hidden + j); dzp.CopyTo(hSums, hRow + hidden + j);
                dnp.CopyTo(dgi, gRow + 2 * hidden + j);
                if (resetAfter)
                {
                    var drp = dnp * new System.Numerics.Vector<float>(ghn, sRow + j) * r * (one - r);
                    drp.CopyTo(dgi, gRow + j); drp.CopyTo(dgh, gRow + j); drp.CopyTo(hSums, hRow + j);
                    var dnr = dnp * r;
                    dnr.CopyTo(dgh, gRow + 2 * hidden + j); dnr.CopyTo(hSums, hRow + 2 * hidden + j);
                }
                else
                {
                    dnp.CopyTo(dgh, gRow + 2 * hidden + j); dnp.CopyTo(dn, dnRow + j);
                }
                (dhv * z).CopyTo(dh, dhRow + j);   // the direct term; the recurrent ones are added after the row
            }
        }
        for (; j < hidden; j++)
        {
            float r = gates[gRow + j], z = gates[gRow + hidden + j], n = gates[gRow + 2 * hidden + j];
            float hp = allH[sRow + j];
            float dhv = gy[yRow + j] + dh[dhRow + j];
            float dnp = dhv * (1f - z) * (1f - n * n);
            float dzp = dhv * (hp - n) * z * (1f - z);
            dgi[gRow + hidden + j] = dzp; dgh[gRow + hidden + j] = dzp; hSums[hRow + hidden + j] = dzp;
            dgi[gRow + 2 * hidden + j] = dnp;
            if (resetAfter)
            {
                float drp = dnp * ghn[sRow + j] * r * (1f - r);
                dgi[gRow + j] = drp; dgh[gRow + j] = drp; hSums[hRow + j] = drp;
                dgh[gRow + 2 * hidden + j] = dnp * r; hSums[hRow + 2 * hidden + j] = dnp * r;
            }
            else
            {
                dgh[gRow + 2 * hidden + j] = dnp; dn[dnRow + j] = dnp;
            }
            dh[dhRow + j] = dhv * z;
        }
    }

    // destination[offset + k] += source[k] for k < count, SIMD-wide.
    private static void AddInto(float[] destination, int offset, ReadOnlySpan<float> source, int count)
    {
        var d = destination.AsSpan(offset, count);
        int k = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated)
        {
            int width = System.Numerics.Vector<float>.Count;
            var dv = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(d);
            var sv = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(source.Slice(0, count));
            for (int v = 0; v < dv.Length; v++) dv[v] += sv[v];
            k = dv.Length * width;
        }
        for (; k < count; k++) d[k] += source[k];
    }

    // Splits the batch into contiguous chunks, one per worker, once a step's work is worth a thread (the LSTM path's
    // rule of thumb); a small batch runs inline.
    private static void ForEachBatchChunk(int batch, int hidden, Action<int, int> body)
    {
        int workers = Math.Min(Environment.ProcessorCount, batch / 8);
        if (workers <= 1 || (long)batch * hidden < 4096) { body(0, batch); return; }
        int size = (batch + workers - 1) / workers;
        AiDotNet.Tensors.Helpers.CpuParallelSettings.LightweightParallel(workers, w =>
        {
            int b0 = w * size, b1 = Math.Min(batch, b0 + size);
            if (b0 < b1) body(b0, b1);
        });
    }

    // The GRU recurrence as recorded ops (the create-graph backward differentiates it), gates in order r, z, n:
    // r = σ(Wir x + bir + Whr h + bhr), z = σ(Wiz x + biz + Whz h + bhz),
    // n = tanh(Win x + bin + r ⊙ (Whn h + bhn)) [reset after] or tanh(Win x + bin + Whn (r ⊙ h) + bhn),
    // h' = (1 - z) ⊙ n + z ⊙ h.
    private static Tensor<T> GruSequenceComposite<T>(IEngine e, Tensor<T> input, Tensor<T>? h0, Tensor<T> wIh,
        Tensor<T> wHh, Tensor<T>? bIh, Tensor<T>? bHh, bool resetAfter)
    {
        int batch = input.Shape[0], seqLen = input.Shape[1], hidden = wHh.Shape[1];
        var wiT = e.TensorTranspose(wIh);                                             // [in, 3H]
        var whRZT = e.TensorTranspose(e.TensorNarrow(wHh, 0, 0, 2 * hidden));         // [H, 2H]
        var whNT = e.TensorTranspose(e.TensorNarrow(wHh, 0, 2 * hidden, hidden));     // [H, H]
        var bi = bIh is null ? null : RecordedOps<T>.R(e, bIh, 1, 3 * hidden);
        var bhRZ = bHh is null ? null : RecordedOps<T>.R(e, e.TensorNarrow(bHh, 0, 0, 2 * hidden), 1, 2 * hidden);
        var bhN = bHh is null ? null : RecordedOps<T>.R(e, e.TensorNarrow(bHh, 0, 2 * hidden, hidden), 1, hidden);
        Tensor<T> h = h0 ?? RecordedOps<T>.Zeros(batch, hidden);
        var ys = new List<Tensor<T>>(seqLen);
        for (int t = 0; t < seqLen; t++)
        {
            var gi = e.TensorMatMul(RecordedOps<T>.At(e, input, 1, t), wiT);           // [B, 3H]
            if (bi is not null) gi = RecordedOps<T>.Add(e, gi, bi);
            var ghRZ = e.TensorMatMul(h, whRZT);                                       // [B, 2H]
            if (bhRZ is not null) ghRZ = RecordedOps<T>.Add(e, ghRZ, bhRZ);
            var rz = e.TensorSigmoid(e.TensorAdd(e.TensorNarrow(gi, 1, 0, 2 * hidden), ghRZ));
            var r = e.TensorNarrow(rz, 1, 0, hidden);
            var z = e.TensorNarrow(rz, 1, hidden, hidden);
            Tensor<T> hn = e.TensorMatMul(resetAfter ? h : e.TensorMultiply(r, h), whNT);
            if (bhN is not null) hn = RecordedOps<T>.Add(e, hn, bhN);
            var candidate = e.TensorNarrow(gi, 1, 2 * hidden, hidden);
            var n = e.Tanh(e.TensorAdd(candidate, resetAfter ? e.TensorMultiply(r, hn) : hn));
            h = e.TensorAdd(e.TensorMultiply(BackwardFunctions<T>.OneMinus(e, z), n), e.TensorMultiply(z, h));
            ys.Add(h);
        }
        return RecordedOps<T>.Stack(e, ys, 1);
    }
}
