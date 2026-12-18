using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <summary>
    /// Fused RWKV-4 time-mixing WKV recurrence over a whole sequence in a SINGLE op
    /// (forward + custom autodiff backward), replacing the ~12 per-timestep tape micro-ops the
    /// decomposed <c>RWKVLayer.TimeMixingForward</c> loop records — the dominant training cost on
    /// long sequences (issue ooples/AiDotNet#1464). The projected receptance/key/value streams
    /// <c>[batch, seqLen, modelDim]</c> are produced by the caller (tape-connected GEMMs); this op
    /// applies the per-position receptance sigmoid internally so the recurrence and its adjoint
    /// never touch the tape per step.
    ///
    /// <para>Paper-faithful RWKV-4 WKV (Peng et al. 2023), the official numerically-stable kernel:
    /// per-CHANNEL scalar state (<c>aa</c> = weighted value sum, <c>bb</c> = weight sum) with a
    /// running max <c>pp</c> so the exponentials never overflow. <c>w[c] = -exp(timeDecay[c])</c>
    /// (the learned static per-channel decay, &lt; 0) and <c>u[c] = timeFirst[c]</c> (the learned
    /// per-channel bonus) are input-independent. For each channel c, with aa=bb=0, pp=-inf:</para>
    /// <code>
    ///   ww = u + k_t;  q = max(pp, ww);  e1 = e^{pp-q};  e2 = e^{ww-q}
    ///   wkv_t = (e1*aa + e2*v_t) / (e1*bb + e2)
    ///   out_t = sigmoid(r_t) * wkv_t
    ///   ww2 = pp + w;  q2 = max(ww2, k_t);  e1b = e^{ww2-q2};  e2b = e^{k_t-q2}
    ///   aa <- e1b*aa + e2b*v_t;  bb <- e1b*bb + e2b;  pp <- q2
    /// </code>
    /// <para>Backward: the running max (<c>q</c>, <c>q2</c>/<c>pp</c>) is a pure stabilizer — it
    /// multiplies numerator and denominator identically and cancels in every ratio, so its gradient
    /// contribution is exactly zero. We therefore treat the max outputs as constants (stop-gradient)
    /// and run clean BPTT through the <c>aa</c>/<c>bb</c> recurrence. This yields the exact gradient
    /// of the (mathematically max-invariant) WKV function, matching the per-timestep tape result.</para>
    /// </summary>
    /// <param name="rProj">Receptance projection [batch, seqLen, modelDim] (pre-sigmoid).</param>
    /// <param name="kProj">Key projection [batch, seqLen, modelDim].</param>
    /// <param name="vProj">Value projection [batch, seqLen, modelDim].</param>
    /// <param name="timeDecay">Per-channel decay parameter [modelDim] (raw; the kernel applies w = -exp(timeDecay)).</param>
    /// <param name="timeFirst">Per-channel bonus parameter [modelDim] (u, applied directly).</param>
    /// <returns>The gated WKV output [batch, seqLen, modelDim] (before the output projection).</returns>
    public virtual Tensor<T> Rwkv4WkvForward<T>(
        Tensor<T> rProj, Tensor<T> kProj, Tensor<T> vProj, Tensor<T> timeDecay, Tensor<T> timeFirst)
    {
        if (rProj is null) throw new ArgumentNullException(nameof(rProj));
        if (kProj is null) throw new ArgumentNullException(nameof(kProj));
        if (vProj is null) throw new ArgumentNullException(nameof(vProj));
        if (timeDecay is null) throw new ArgumentNullException(nameof(timeDecay));
        if (timeFirst is null) throw new ArgumentNullException(nameof(timeFirst));
        if (rProj.Rank != 3)
            throw new ArgumentException($"Rwkv4WkvForward expects rank-3 inputs [batch, seqLen, modelDim]; got rank {rProj.Rank}.", nameof(rProj));

        int batch = rProj.Shape[0];
        int seqLen = rProj.Shape[1];
        int modelDim = rProj.Shape[2];

        EnsureSameShape(rProj, kProj, nameof(kProj));
        EnsureSameShape(rProj, vProj, nameof(vProj));
        if (timeDecay.Length != modelDim)
            throw new ArgumentException($"timeDecay length ({timeDecay.Length}) must equal modelDim ({modelDim}).", nameof(timeDecay));
        if (timeFirst.Length != modelDim)
            throw new ArgumentException($"timeFirst length ({timeFirst.Length}) must equal modelDim ({modelDim}).", nameof(timeFirst));

        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
        {
            var capturedR = rProj;
            var capturedK = kProj;
            var capturedV = vProj;
            var capturedTimeDecay = timeDecay;
            var capturedTimeFirst = timeFirst;
            return scope.RecordVariadic(
                LazyNodeType.Custom,
                "Rwkv4Wkv",
                new[] { rProj, kProj, vProj, timeDecay, timeFirst },
                new[] { batch, seqLen, modelDim },
                (eng, output) =>
                {
                    var result = eng.Rwkv4WkvForward(
                        capturedR, capturedK, capturedV, capturedTimeDecay, capturedTimeFirst);
                    DirectGpuTensorEngine.CopyResultInto(eng, result, output);
                },
                Rwkv4WkvBackward<T>,
                null);
        }

        var output = new Tensor<T>(new[] { batch, seqLen, modelDim });

        if (typeof(T) == typeof(double))
        {
            Rwkv4ForwardDouble(
                (double[])(object)rProj.GetDataArray()!, (double[])(object)kProj.GetDataArray()!,
                (double[])(object)vProj.GetDataArray()!, (double[])(object)timeDecay.GetDataArray()!,
                (double[])(object)timeFirst.GetDataArray()!, (double[])(object)output.GetDataArray()!,
                batch, seqLen, modelDim);
        }
        else
        {
            Rwkv4ForwardGeneric<T>(
                rProj.GetDataArray()!, kProj.GetDataArray()!, vProj.GetDataArray()!,
                timeDecay.GetDataArray()!, timeFirst.GetDataArray()!, output.GetDataArray()!,
                batch, seqLen, modelDim);
        }

        // Record ONE tape node for the whole recurrence with a custom BPTT backward.
        if (DifferentiableOps.IsRecording<T>())
        {
            DifferentiableOps.RecordIfActive<T>(
                "Rwkv4Wkv", output,
                new[] { rProj, kProj, vProj, timeDecay, timeFirst },
                Rwkv4WkvBackward<T>,
                savedState: null);
        }

        return output;
    }

    // ── Double fast path ─────────────────────────────────────────────────────────────────
    [MethodImpl(Hot)]
    private static void Rwkv4ForwardDouble(
        double[] R, double[] K, double[] V, double[] timeDecay, double[] timeFirst, double[] outp,
        int batch, int seqLen, int modelDim)
    {
        var pool = ArrayPool<double>.Shared;
        var w = pool.Rent(modelDim);
        try
        {
        for (int c = 0; c < modelDim; c++) w[c] = -Math.Exp(timeDecay[c]);
        // u = timeFirst (used directly).

        // Each channel c has an independent (aa, bb, pp) running state; parallelize over c with b kept
        // outer (per-channel dTimeDecay/dTimeFirst accumulate across batch in the backward). Local scalar
        // state + disjoint output writes — fully lock-free.
        for (int b = 0; b < batch; b++)
        {
            int bIdx = b;
            CpuParallelSettings.ParallelForChunks(modelDim, RgLruChannelGrain, [MethodImpl(Hot)] (cStart, cCount) =>
            {
                int cEnd = cStart + cCount;
                for (int c = cStart; c < cEnd; c++)
                {
                    double aac = 0.0, bbc = 0.0, ppc = double.NegativeInfinity;
                    double wc = w[c], u = timeFirst[c];
                    for (int t = 0; t < seqLen; t++)
                    {
                        int baseOff = (bIdx * seqLen + t) * modelDim;
                        double k = K[baseOff + c];
                        double v = V[baseOff + c];

                        // Output for token t (current key boosted by the time-first bonus u).
                        double ww = u + k;
                        double q = Math.Max(ppc, ww);
                        double e1 = Math.Exp(ppc - q);
                        double e2 = Math.Exp(ww - q);
                        double wkv = (e1 * aac + e2 * v) / (e1 * bbc + e2);
                        outp[baseOff + c] = Sig(R[baseOff + c]) * wkv;

                        // State update with the static decay w (no bonus on the carried state).
                        double ww2 = ppc + wc;
                        double q2 = Math.Max(ww2, k);
                        double e1b = Math.Exp(ww2 - q2);
                        double e2b = Math.Exp(k - q2);
                        aac = e1b * aac + e2b * v;
                        bbc = e1b * bbc + e2b;
                        ppc = q2;
                    }
                }
            });
        }
        }
        finally
        {
            pool.Return(w);
        }
    }

    [MethodImpl(Hot)]
    private static void Rwkv4BackwardDouble(
        double[] dOut, double[] R, double[] K, double[] V, double[] timeDecay, double[] timeFirst,
        double[] dR, double[] dK, double[] dV, double[] dTimeDecay, double[] dTimeFirst,
        int batch, int seqLen, int modelDim)
    {
        var pool = ArrayPool<double>.Shared;
        var w = pool.Rent(modelDim);
        // dw accumulates the grad of w[c] = -exp(timeDecay[c]); converted to dTimeDecay at the end.
        var dw = pool.Rent(modelDim); // one slot per channel — disjoint across c-threads
        try
        {
        for (int c = 0; c < modelDim; c++) w[c] = -Math.Exp(timeDecay[c]);
        Array.Clear(dw, 0, modelDim);

        // Parallelize over channel c (independent (aa,bb,pp) recurrence); keep b outer so dw/dTimeFirst
        // accumulate across batch serially. Each c owns private scalar state + private seqLen trajectories.
        for (int b = 0; b < batch; b++)
        {
            int bIdx = b;
            CpuParallelSettings.ParallelForChunks(modelDim, RgLruChannelGrain, [MethodImpl(Hot)] (cStart, cCount) =>
            {
                var aaTrajC = pool.Rent(seqLen);
                var bbTrajC = pool.Rent(seqLen);
                var ppTrajC = pool.Rent(seqLen);
                try
                {
                int cEnd = cStart + cCount;
                for (int c = cStart; c < cEnd; c++)
                {
                    double wc = w[c], u = timeFirst[c];

                    // Forward recompute, saving this channel's post-update state trajectory.
                    double aac = 0.0, bbc = 0.0, ppc = double.NegativeInfinity;
                    for (int t = 0; t < seqLen; t++)
                    {
                        int baseOff = (bIdx * seqLen + t) * modelDim;
                        double k = K[baseOff + c];
                        double v = V[baseOff + c];
                        double ww2 = ppc + wc;
                        double q2 = Math.Max(ww2, k);
                        double e1b = Math.Exp(ww2 - q2);
                        double e2b = Math.Exp(k - q2);
                        aac = e1b * aac + e2b * v;
                        bbc = e1b * bbc + e2b;
                        ppc = q2;
                        aaTrajC[t] = aac;
                        bbTrajC[t] = bbc;
                        ppTrajC[t] = ppc;
                    }

                    // Reverse sweep. dAac/dBbc carry the adjoint of the post-update state from t+1.
                    double dAac = 0.0, dBbc = 0.0;
                    for (int t = seqLen - 1; t >= 0; t--)
                    {
                        int baseOff = (bIdx * seqLen + t) * modelDim;
                        double k = K[baseOff + c];
                        double v = V[baseOff + c];

                        // Pre-update state entering step t (post-update state of t-1).
                        double aaPrev = t > 0 ? aaTrajC[t - 1] : 0.0;
                        double bbPrev = t > 0 ? bbTrajC[t - 1] : 0.0;
                        double ppPrev = t > 0 ? ppTrajC[t - 1] : double.NegativeInfinity;
                        double ppCur = ppTrajC[t];

                        // Output recompute (q, pp treated as constants).
                        double ww = u + k;
                        double q = Math.Max(ppPrev, ww);
                        double e1 = Math.Exp(ppPrev - q);
                        double e2 = Math.Exp(ww - q);
                        double den = e1 * bbPrev + e2;
                        double num = e1 * aaPrev + e2 * v;
                        double wkv = num / den;
                        double sr = Sig(R[baseOff + c]);

                        // Output backward: out = sr * wkv.
                        double dO = dOut[baseOff + c];
                        dR[baseOff + c] += dO * wkv * sr * (1.0 - sr);
                        double gWkv = dO * sr;
                        double dNum = gWkv / den;
                        double dDen = -gWkv * wkv / den;
                        // num = e1*aaPrev + e2*v ; den = e1*bbPrev + e2 (e1 constant in pp).
                        double dAaFromOut = dNum * e1;
                        double dBbFromOut = dDen * e1;
                        dV[baseOff + c] += dNum * e2;
                        double dE2 = dNum * v + dDen;          // e2 = exp(u + k - q)
                        dK[baseOff + c] += dE2 * e2;            // de2/dk = e2
                        dTimeFirst[c] += dE2 * e2;              // de2/du = e2

                        // State-update recompute (ww2, q2=ppCur constants).
                        double ww2 = ppPrev + wc;
                        double e1b = Math.Exp(ww2 - ppCur);
                        double e2b = Math.Exp(k - ppCur);

                        // State-update backward: aa_t = e1b*aaPrev + e2b*v ; bb_t = e1b*bbPrev + e2b.
                        double dAt = dAac;
                        double dBt = dBbc;
                        double dE1b = dAt * aaPrev + dBt * bbPrev;   // e1b = exp(ppPrev + w - ppCur)
                        dw[c] += dE1b * e1b;                          // de1b/dw = e1b
                        dV[baseOff + c] += dAt * e2b;
                        double dE2b = dAt * v + dBt;                 // e2b = exp(k - ppCur)
                        dK[baseOff + c] += dE2b * e2b;                // de2b/dk = e2b

                        // Adjoint flowing to the pre-update state (for step t-1): from the update
                        // (e1b factor) and from this step's output (e1 factor).
                        dAac = dAt * e1b + dAaFromOut;
                        dBbc = dBt * e1b + dBbFromOut;
                    }
                }
                }
                finally
                {
                    pool.Return(aaTrajC);
                    pool.Return(bbTrajC);
                    pool.Return(ppTrajC);
                }
            });
        }

        // Chain w = -exp(timeDecay) -> dTimeDecay = dw * dw/dTimeDecay = dw * (-exp(timeDecay)) = dw * w.
        for (int c = 0; c < modelDim; c++)
            dTimeDecay[c] += dw[c] * w[c];
        }
        finally
        {
            pool.Return(w);
            pool.Return(dw);
        }
    }

    // ── Generic-T path (correct for any numeric T; used for non-double) ──────────────────
    private static void Rwkv4ForwardGeneric<T>(
        T[] R, T[] K, T[] V, T[] timeDecay, T[] timeFirst, T[] outp,
        int batch, int seqLen, int modelDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var pool = ArrayPool<T>.Shared;
#if NETCOREAPP2_1_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        bool clear = RuntimeHelpers.IsReferenceOrContainsReferences<T>();
#else
        bool clear = !typeof(T).IsValueType;
#endif
        var w = pool.Rent(modelDim);
        try
        {
        for (int c = 0; c < modelDim; c++) w[c] = ops.Negate(ops.Exp(timeDecay[c]));
        T negInf = ops.FromDouble(-1e38);

        // Channel-parallel with b outer; per-channel local scalar state. See Rwkv4ForwardDouble.
        for (int b = 0; b < batch; b++)
        {
            int bIdx = b;
            CpuParallelSettings.ParallelForChunks(modelDim, RgLruChannelGrain, (cStart, cCount) =>
            {
                int cEnd = cStart + cCount;
                for (int c = cStart; c < cEnd; c++)
                {
                    T wc = w[c], u = timeFirst[c];
                    T aac = ops.Zero, bbc = ops.Zero, ppc = negInf;
                    for (int t = 0; t < seqLen; t++)
                    {
                        int baseOff = (bIdx * seqLen + t) * modelDim;
                        T k = K[baseOff + c];
                        T v = V[baseOff + c];
                        T ww = ops.Add(u, k);
                        T q = MaxT(ops, ppc, ww);
                        T e1 = ops.Exp(ops.Subtract(ppc, q));
                        T e2 = ops.Exp(ops.Subtract(ww, q));
                        T wkv = ops.Divide(
                            ops.Add(ops.Multiply(e1, aac), ops.Multiply(e2, v)),
                            ops.Add(ops.Multiply(e1, bbc), e2));
                        outp[baseOff + c] = ops.Multiply(SigGeneric(ops, R[baseOff + c]), wkv);

                        T ww2 = ops.Add(ppc, wc);
                        T q2 = MaxT(ops, ww2, k);
                        T e1b = ops.Exp(ops.Subtract(ww2, q2));
                        T e2b = ops.Exp(ops.Subtract(k, q2));
                        aac = ops.Add(ops.Multiply(e1b, aac), ops.Multiply(e2b, v));
                        bbc = ops.Add(ops.Multiply(e1b, bbc), e2b);
                        ppc = q2;
                    }
                }
            });
        }
        }
        finally
        {
            pool.Return(w, clear);
        }
    }

    private static void Rwkv4BackwardGeneric<T>(
        T[] dOut, T[] R, T[] K, T[] V, T[] timeDecay, T[] timeFirst,
        T[] dR, T[] dK, T[] dV, T[] dTimeDecay, T[] dTimeFirst,
        int batch, int seqLen, int modelDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var pool = ArrayPool<T>.Shared;
#if NETCOREAPP2_1_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        bool clear = RuntimeHelpers.IsReferenceOrContainsReferences<T>();
#else
        bool clear = !typeof(T).IsValueType;
#endif
        T one = ops.One;
        var w = pool.Rent(modelDim);
        var dw = pool.Rent(modelDim);
        try
        {
        for (int c = 0; c < modelDim; c++) w[c] = ops.Negate(ops.Exp(timeDecay[c]));
        T negInf = ops.FromDouble(-1e38);

        for (int c = 0; c < modelDim; c++) dw[c] = ops.Zero;

        // Channel-parallel with b outer; per-channel local state + private trajectories. See double path.
        for (int b = 0; b < batch; b++)
        {
            int bIdx = b;
            CpuParallelSettings.ParallelForChunks(modelDim, RgLruChannelGrain, (cStart, cCount) =>
            {
                var aaTrajC = pool.Rent(seqLen);
                var bbTrajC = pool.Rent(seqLen);
                var ppTrajC = pool.Rent(seqLen);
                try
                {
                int cEnd = cStart + cCount;
                for (int c = cStart; c < cEnd; c++)
                {
                    T wc = w[c], u = timeFirst[c];

                    T aac = ops.Zero, bbc = ops.Zero, ppc = negInf;
                    for (int t = 0; t < seqLen; t++)
                    {
                        int baseOff = (bIdx * seqLen + t) * modelDim;
                        T k = K[baseOff + c];
                        T v = V[baseOff + c];
                        T ww2 = ops.Add(ppc, wc);
                        T q2 = MaxT(ops, ww2, k);
                        T e1b = ops.Exp(ops.Subtract(ww2, q2));
                        T e2b = ops.Exp(ops.Subtract(k, q2));
                        aac = ops.Add(ops.Multiply(e1b, aac), ops.Multiply(e2b, v));
                        bbc = ops.Add(ops.Multiply(e1b, bbc), e2b);
                        ppc = q2;
                        aaTrajC[t] = aac;
                        bbTrajC[t] = bbc;
                        ppTrajC[t] = ppc;
                    }

                    T dAac = ops.Zero, dBbc = ops.Zero;
                    for (int t = seqLen - 1; t >= 0; t--)
                    {
                        int baseOff = (bIdx * seqLen + t) * modelDim;
                        T k = K[baseOff + c];
                        T v = V[baseOff + c];
                        T aaPrev = t > 0 ? aaTrajC[t - 1] : ops.Zero;
                        T bbPrev = t > 0 ? bbTrajC[t - 1] : ops.Zero;
                        T ppPrev = t > 0 ? ppTrajC[t - 1] : negInf;
                        T ppCur = ppTrajC[t];

                        T ww = ops.Add(u, k);
                        T q = MaxT(ops, ppPrev, ww);
                        T e1 = ops.Exp(ops.Subtract(ppPrev, q));
                        T e2 = ops.Exp(ops.Subtract(ww, q));
                        T den = ops.Add(ops.Multiply(e1, bbPrev), e2);
                        T num = ops.Add(ops.Multiply(e1, aaPrev), ops.Multiply(e2, v));
                        T wkv = ops.Divide(num, den);
                        T sr = SigGeneric(ops, R[baseOff + c]);

                        T dO = dOut[baseOff + c];
                        dR[baseOff + c] = ops.Add(dR[baseOff + c],
                            ops.Multiply(ops.Multiply(dO, wkv), ops.Multiply(sr, ops.Subtract(one, sr))));
                        T gWkv = ops.Multiply(dO, sr);
                        T dNum = ops.Divide(gWkv, den);
                        T dDen = ops.Divide(ops.Negate(ops.Multiply(gWkv, wkv)), den);
                        T dAaFromOut = ops.Multiply(dNum, e1);
                        T dBbFromOut = ops.Multiply(dDen, e1);
                        dV[baseOff + c] = ops.Add(dV[baseOff + c], ops.Multiply(dNum, e2));
                        T dE2 = ops.Add(ops.Multiply(dNum, v), dDen);
                        dK[baseOff + c] = ops.Add(dK[baseOff + c], ops.Multiply(dE2, e2));
                        dTimeFirst[c] = ops.Add(dTimeFirst[c], ops.Multiply(dE2, e2));

                        T ww2 = ops.Add(ppPrev, wc);
                        T e1b = ops.Exp(ops.Subtract(ww2, ppCur));
                        T e2b = ops.Exp(ops.Subtract(k, ppCur));
                        T dAt = dAac;
                        T dBt = dBbc;
                        T dE1b = ops.Add(ops.Multiply(dAt, aaPrev), ops.Multiply(dBt, bbPrev));
                        dw[c] = ops.Add(dw[c], ops.Multiply(dE1b, e1b));
                        dV[baseOff + c] = ops.Add(dV[baseOff + c], ops.Multiply(dAt, e2b));
                        T dE2b = ops.Add(ops.Multiply(dAt, v), dBt);
                        dK[baseOff + c] = ops.Add(dK[baseOff + c], ops.Multiply(dE2b, e2b));

                        dAac = ops.Add(ops.Multiply(dAt, e1b), dAaFromOut);
                        dBbc = ops.Add(ops.Multiply(dBt, e1b), dBbFromOut);
                    }
                }
                }
                finally
                {
                    pool.Return(aaTrajC, clear);
                    pool.Return(bbTrajC, clear);
                    pool.Return(ppTrajC, clear);
                }
            });
        }

        for (int c = 0; c < modelDim; c++)
            dTimeDecay[c] = ops.Add(dTimeDecay[c], ops.Multiply(dw[c], w[c]));
        }
        finally
        {
            pool.Return(w, clear);
            pool.Return(dw, clear);
        }
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static T MaxT<T>(INumericOperations<T> ops, T a, T b)
        => ops.GreaterThan(a, b) ? a : b;

    [MethodImpl(Hot)]
    private static int[] ShapeOf<T>(Tensor<T> t)
    {
        var s = new int[t.Rank];
        for (int i = 0; i < t.Rank; i++) s[i] = t.Shape[i];
        return s;
    }

    private static void Rwkv4WkvBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var rProj = inputs[0];
        var kProj = inputs[1];
        var vProj = inputs[2];
        var timeDecay = inputs[3];
        var timeFirst = inputs[4];

        // Under create-graph the gradient must itself be differentiable: differentiate the scan written as recorded ops.
        if (BackwardFunctions<T>.CreatesGraph && Rwkv4WkvBackwardCreateGraph<T>(gradOutput, inputs, engine, grads, rProj, kProj, vProj, timeDecay, timeFirst))
            return;

        int batch = rProj.Shape[0];
        int seqLen = rProj.Shape[1];
        int modelDim = rProj.Shape[2];

        var dR = new Tensor<T>(new[] { batch, seqLen, modelDim });
        var dK = new Tensor<T>(new[] { batch, seqLen, modelDim });
        var dV = new Tensor<T>(new[] { batch, seqLen, modelDim });
        // Allocate the per-channel param grads with the SAME shape as the inputs
        // (timeDecay is [modelDim]; timeFirst may be [numHeads, headDim] — same
        // flat length, different rank) so AccumulateGrad shape-matches. The
        // kernels index purely by flat channel c, so the backing array layout
        // is identical regardless of rank.
        var dTimeDecay = new Tensor<T>(ShapeOf(timeDecay));
        var dTimeFirst = new Tensor<T>(ShapeOf(timeFirst));

        if (typeof(T) == typeof(double))
        {
            Rwkv4BackwardDouble(
                (double[])(object)gradOutput.GetDataArray()!,
                (double[])(object)rProj.GetDataArray()!, (double[])(object)kProj.GetDataArray()!,
                (double[])(object)vProj.GetDataArray()!, (double[])(object)timeDecay.GetDataArray()!,
                (double[])(object)timeFirst.GetDataArray()!,
                (double[])(object)dR.GetDataArray()!, (double[])(object)dK.GetDataArray()!,
                (double[])(object)dV.GetDataArray()!, (double[])(object)dTimeDecay.GetDataArray()!,
                (double[])(object)dTimeFirst.GetDataArray()!,
                batch, seqLen, modelDim);
        }
        else
        {
            Rwkv4BackwardGeneric<T>(
                gradOutput.GetDataArray()!,
                rProj.GetDataArray()!, kProj.GetDataArray()!, vProj.GetDataArray()!,
                timeDecay.GetDataArray()!, timeFirst.GetDataArray()!,
                dR.GetDataArray()!, dK.GetDataArray()!, dV.GetDataArray()!,
                dTimeDecay.GetDataArray()!, dTimeFirst.GetDataArray()!,
                batch, seqLen, modelDim);
        }

        if (DifferentiableOps.IsGradientRequired(rProj)) DifferentiableOps.AccumulateGrad(grads, rProj, dR, engine);
        if (DifferentiableOps.IsGradientRequired(kProj)) DifferentiableOps.AccumulateGrad(grads, kProj, dK, engine);
        if (DifferentiableOps.IsGradientRequired(vProj)) DifferentiableOps.AccumulateGrad(grads, vProj, dV, engine);
        if (DifferentiableOps.IsGradientRequired(timeDecay)) DifferentiableOps.AccumulateGrad(grads, timeDecay, dTimeDecay, engine);
        if (DifferentiableOps.IsGradientRequired(timeFirst)) DifferentiableOps.AccumulateGrad(grads, timeFirst, dTimeFirst, engine);
    }

    // The create-graph path of Rwkv4WkvBackward, kept out of it so its first-order path allocates no closure.
    private static bool Rwkv4WkvBackwardCreateGraph<T>(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> rProj,
            Tensor<T> kProj,
            Tensor<T> vProj,
            Tensor<T> timeDecay,
            Tensor<T> timeFirst)
        => BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => Rwkv4WkvComposite(e, rProj, kProj, vProj, timeDecay, timeFirst));

    // The WKV recurrence as recorded ops: a_{t+1} = e^w a_t + e^{k_t} v_t, b_{t+1} = e^w b_t + e^{k_t},
    // y_t = σ(r_t) (a_t + e^{u+k_t} v_t) / (b_t + e^{u+k_t}), w = -exp(timeDecay), in the kernel's max-subtracted form:
    // a and b are carried scaled by e^{-p_t}, p_t the running maximum exponent, so no exponential ever sees an argument
    // above 0 whatever the range of the keys (a single global shift underflowed once keys spanned more than ~700).
    // Every p is a constant: the value does not depend on it (it cancels between numerator and denominator, and in the
    // carried state), so neither does any derivative, and treating it as one keeps max's kink out of the graph.
    private static Tensor<T> Rwkv4WkvComposite<T>(IEngine e, Tensor<T> rProj, Tensor<T> kProj, Tensor<T> vProj,
        Tensor<T> timeDecay, Tensor<T> timeFirst)
    {
        int batch = rProj.Shape[0], seqLen = rProj.Shape[1], modelDim = rProj.Shape[2];
        var ops = MathHelper.GetNumericOperations<T>();
        var kValues = RoIAlignPlan.ToDoubles(kProj);
        var uValues = RoIAlignPlan.ToDoubles(timeFirst);
        var wValues = RoIAlignPlan.ToDoubles(timeDecay);
        for (int c = 0; c < wValues.Length; c++) wValues[c] = -Math.Exp(wValues[c]);

        var w = RecordedOps<T>.R(e, e.TensorNegate(e.TensorExp(RecordedOps<T>.R(e, timeDecay, modelDim))), 1, modelDim);
        var u2 = RecordedOps<T>.R(e, timeFirst, 1, modelDim);
        Tensor<T> aa = RecordedOps<T>.Zeros(batch, modelDim);
        Tensor<T> bb = RecordedOps<T>.Zeros(batch, modelDim);
        // An empty state: e^{pp - p} is exactly 0 for any finite p.
        var pp = new double[batch * modelDim];
        for (int i = 0; i < pp.Length; i++) pp[i] = -1e30;
        var ys = new List<Tensor<T>>(seqLen);
        for (int t = 0; t < seqLen; t++)
        {
            var kt = RecordedOps<T>.At(e, kProj, 1, t);
            var vt = RecordedOps<T>.At(e, vProj, 1, t);

            // Output: p = max(pp, u + k_t).
            var p = new double[pp.Length];
            var e1Values = new double[pp.Length];
            for (int b = 0; b < batch; b++)
                for (int c = 0; c < modelDim; c++)
                {
                    int i = b * modelDim + c;
                    p[i] = Math.Max(pp[i], uValues[c] + kValues[(b * seqLen + t) * modelDim + c]);
                    e1Values[i] = Math.Exp(pp[i] - p[i]);
                }
            var e1 = Rwkv4Constant<T>(e1Values, batch, modelDim, ops);
            var e2 = e.TensorExp(e.TensorSubtract(RecordedOps<T>.Add(e, kt, u2), Rwkv4Constant<T>(p, batch, modelDim, ops)));
            var wkv = e.TensorDivide(e.TensorAdd(e.TensorMultiply(e1, aa), e.TensorMultiply(e2, vt)),
                e.TensorAdd(e.TensorMultiply(e1, bb), e2));
            ys.Add(e.TensorMultiply(e.TensorSigmoid(RecordedOps<T>.At(e, rProj, 1, t)), wkv));

            // State: p' = max(pp + w, k_t).
            var next = new double[pp.Length];
            for (int b = 0; b < batch; b++)
                for (int c = 0; c < modelDim; c++)
                {
                    int i = b * modelDim + c;
                    next[i] = Math.Max(pp[i] + wValues[c], kValues[(b * seqLen + t) * modelDim + c]);
                }
            var nextT = Rwkv4Constant<T>(next, batch, modelDim, ops);
            var decayFactor = e.TensorExp(e.TensorSubtract(RecordedOps<T>.Add(e, w, Rwkv4Constant<T>(pp, batch, modelDim, ops)), nextT));
            var keyFactor = e.TensorExp(e.TensorSubtract(kt, nextT));
            aa = e.TensorAdd(e.TensorMultiply(decayFactor, aa), e.TensorMultiply(keyFactor, vt));
            bb = e.TensorAdd(e.TensorMultiply(decayFactor, bb), keyFactor);
            pp = next;
        }
        return RecordedOps<T>.Stack(e, ys, 1);
    }

    [ScalarKernel("Converts a few host-computed per-step exponent shifts that seed a recorded composite.")]
    private static Tensor<T> Rwkv4Constant<T>(double[] values, int batch, int modelDim, INumericOperations<T> ops)
    {
        var data = new T[values.Length];
        for (int i = 0; i < data.Length; i++) data[i] = ops.FromDouble(values[i]);
        return new Tensor<T>(data, new[] { batch, modelDim });
    }
}
