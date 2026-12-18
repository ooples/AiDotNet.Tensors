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
    /// Ceiling on |ds/da| for s = sqrt(1 - a^2) in the RG-LRU backward pass.
    /// </summary>
    /// <remarks>
    /// From RecurrentGemma (Botev et al., 2024), Section 2: "when backpropagating through the square
    /// root operation in the recurrent layers, we always clip the derivative to a maximum value of
    /// 1000 for stability." The derivative is -a/sqrt(1 - a^2), which diverges as a approaches 1 --
    /// and Griffin's own initialization (Section 2.4, a^c sampled from [0.9, 0.999] with c = 8) puts
    /// a in roughly [0.987, 0.9999], so approaching 1 is the designed operating point rather than an
    /// edge case. Skipping the term only at s == 0 leaves it unbounded just above that threshold.
    /// </remarks>
    private const double SqrtDerivativeClip = 1000.0;

    /// <summary>
    /// Fused Real-Gated Linear Recurrent Unit (RG-LRU) scan over a whole sequence in a SINGLE op
    /// (forward + custom autodiff backward), replacing the per-timestep tape micro-ops the decomposed
    /// <c>RealGatedLinearRecurrenceLayer.GatedRecurrenceForward</c> loop records — the core sequence
    /// mixer of Griffin / Hawk / RecurrentGemma (De et al. 2024; issue ooples/AiDotNet#1464). Inputs are
    /// the per-position value/gate streams (the value and gates are projected by the caller); the
    /// per-channel recurrence is, with base = sigmoid(-decay) = exp(-softplus(decay)) and h[ch] = 0:
    /// <code>
    ///   a_t   = recGate_t * base                       (input-modulated decay, in (0,1))
    ///   s_t   = sqrt(max(0, 1 - a_t^2))                (magnitude-preserving input scale)
    ///   h_t   = a_t * h_{t-1} + s_t * (inpGate_t * v_t)
    ///   y_t   = h_t
    /// </code>
    /// Records one tape node whose backward is the exact BPTT adjoint, so it is differentiable under an
    /// active <c>GradientTape</c>.
    /// </summary>
    /// <param name="value">Value stream v [batch, seqLen, recDim] (already x·W_v).</param>
    /// <param name="recGate">Recurrence gate r [batch, seqLen, recDim] (post-sigmoid, in (0,1)).</param>
    /// <param name="inpGate">Input gate i [batch, seqLen, recDim] (post-sigmoid, in (0,1)).</param>
    /// <param name="decay">Per-channel learned decay [recDim] (raw; base = sigmoid(-decay)).</param>
    /// <returns>The recurrence output h [batch, seqLen, recDim].</returns>
    public virtual Tensor<T> RgLruScanForward<T>(
        Tensor<T> value, Tensor<T> recGate, Tensor<T> inpGate, Tensor<T> decay)
    {
        if (value is null) throw new ArgumentNullException(nameof(value));
        if (recGate is null) throw new ArgumentNullException(nameof(recGate));
        if (inpGate is null) throw new ArgumentNullException(nameof(inpGate));
        if (decay is null) throw new ArgumentNullException(nameof(decay));
        if (value.Rank != 3)
            throw new ArgumentException($"RgLruScanForward expects rank-3 inputs [batch, seqLen, recDim]; got rank {value.Rank}.", nameof(value));

        int batch = value.Shape[0];
        int seqLen = value.Shape[1];
        int recDim = value.Shape[2];
        EnsureSameShape(value, recGate, nameof(recGate));
        EnsureSameShape(value, inpGate, nameof(inpGate));
        if (decay.Length != recDim)
            throw new ArgumentException($"decay length ({decay.Length}) must equal recDim ({recDim}).", nameof(decay));

        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
        {
            var capturedValue = value;
            var capturedRecGate = recGate;
            var capturedInpGate = inpGate;
            var capturedDecay = decay;
            return scope.RecordVariadic(
                LazyNodeType.Custom,
                "RgLruScan",
                new[] { value, recGate, inpGate, decay },
                new[] { batch, seqLen, recDim },
                (eng, output) =>
                {
                    var result = eng.RgLruScanForward(
                        capturedValue, capturedRecGate, capturedInpGate, capturedDecay);
                    DirectGpuTensorEngine.CopyResultInto(eng, result, output);
                },
                RgLruScanBackward<T>,
                null);
        }

        var output = new Tensor<T>(new[] { batch, seqLen, recDim });

        if (typeof(T) == typeof(double))
        {
            RgLruForwardDouble(
                (double[])(object)value.GetDataArray()!, (double[])(object)recGate.GetDataArray()!,
                (double[])(object)inpGate.GetDataArray()!, (double[])(object)decay.GetDataArray()!,
                (double[])(object)output.GetDataArray()!, batch, seqLen, recDim);
        }
        else
        {
            RgLruForwardGeneric<T>(
                value.GetDataArray()!, recGate.GetDataArray()!, inpGate.GetDataArray()!,
                decay.GetDataArray()!, output.GetDataArray()!, batch, seqLen, recDim);
        }

        if (DifferentiableOps.IsRecording<T>())
        {
            DifferentiableOps.RecordIfActive<T>(
                "RgLruScan", output,
                new[] { value, recGate, inpGate, decay },
                RgLruScanBackward<T>,
                savedState: null);
        }

        return output;
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static double SigD(double x) => 1.0 / (1.0 + Math.Exp(-x));

    // ── Double fast path ─────────────────────────────────────────────────────────────────
    [MethodImpl(Hot)]
    private static void RgLruForwardDouble(
        double[] V, double[] R, double[] I, double[] decay, double[] outp,
        int batch, int seqLen, int recDim)
    {
        var pool = ArrayPool<double>.Shared;
        var baseDecay = pool.Rent(recDim);
        try
        {
        for (int c = 0; c < recDim; c++) baseDecay[c] = SigD(-decay[c]);

        // Each recurrent channel c evolves an independent scalar state, so c is parallelizable; keep b
        // outer (the per-channel gradients dBase/dDecay accumulate across batch in the backward). Local
        // scalar state + disjoint output writes — fully lock-free.
        for (int b = 0; b < batch; b++)
        {
            int bb = b;
            CpuParallelSettings.ParallelForChunks(recDim, RgLruChannelGrain, [MethodImpl(Hot)] (cStart, cCount) =>
            {
                int cEnd = cStart + cCount;
                for (int c = cStart; c < cEnd; c++)
                {
                    double hc = 0.0;
                    double bdc = baseDecay[c];
                    for (int t = 0; t < seqLen; t++)
                    {
                        int off = (bb * seqLen + t) * recDim;
                        double a = R[off + c] * bdc;
                        double oneMinus = 1.0 - a * a;
                        double s = oneMinus > 0.0 ? Math.Sqrt(oneMinus) : 0.0;
                        hc = a * hc + s * (I[off + c] * V[off + c]);
                        outp[off + c] = hc;
                    }
                }
            });
        }
        }
        finally
        {
            pool.Return(baseDecay);
        }
    }

    /// <summary>
    /// Minimum recurrent channels per parallel chunk for the channel-parallel scan kernels (RG-LRU,
    /// RWKV-4). Each channel owns a private scalar state and writes disjoint output/gradient slots.
    /// </summary>
    private const int RgLruChannelGrain = 8;

    [MethodImpl(Hot)]
    private static void RgLruBackwardDouble(
        double[] dOut, double[] V, double[] R, double[] I, double[] decay,
        double[] dV, double[] dR, double[] dI, double[] dDecay,
        int batch, int seqLen, int recDim)
    {
        var pool = ArrayPool<double>.Shared;
        var baseDecay = pool.Rent(recDim);
        var dBase = pool.Rent(recDim); // [recDim], one slot per channel — disjoint across c-threads
        try
        {
        for (int c = 0; c < recDim; c++) baseDecay[c] = SigD(-decay[c]);
        Array.Clear(dBase, 0, recDim);

        // Parallelize over channel c (independent scalar recurrence); keep b outer so dBase accumulates
        // across batch serially. Each c owns a private scalar state + a private seqLen trajectory.
        for (int b = 0; b < batch; b++)
        {
            int bb = b;
            CpuParallelSettings.ParallelForChunks(recDim, RgLruChannelGrain, [MethodImpl(Hot)] (cStart, cCount) =>
            {
                var hTrajC = pool.Rent(seqLen); // this channel's post-update state over time
                try
                {
                int cEnd = cStart + cCount;
                for (int c = cStart; c < cEnd; c++)
                {
                    double bd = baseDecay[c];

                    // Forward recompute for this channel, saving its post-update state trajectory.
                    double hc = 0.0;
                    for (int t = 0; t < seqLen; t++)
                    {
                        int off = (bb * seqLen + t) * recDim;
                        double a = R[off + c] * bd;
                        double oneMinus = 1.0 - a * a;
                        double s = oneMinus > 0.0 ? Math.Sqrt(oneMinus) : 0.0;
                        hc = a * hc + s * (I[off + c] * V[off + c]);
                        hTrajC[t] = hc;
                    }

                    // Reverse sweep. dHc carries the adjoint of h_t from t+1 (and y_t = h_t).
                    double dHc = 0.0;
                    for (int t = seqLen - 1; t >= 0; t--)
                    {
                        int off = (bb * seqLen + t) * recDim;
                        double a = R[off + c] * bd;
                        double oneMinus = 1.0 - a * a;
                        double s = oneMinus > 0.0 ? Math.Sqrt(oneMinus) : 0.0;
                        double iv = I[off + c] * V[off + c];
                        double hPrev = t > 0 ? hTrajC[t - 1] : 0.0;

                        // y_t = h_t.
                        double dh = dHc + dOut[off + c];

                        // h_t = a*hPrev + s*(i*v).
                        double dG = dh * s;
                        dI[off + c] += dG * V[off + c];
                        dV[off + c] += dG * I[off + c];

                        double dS = dh * iv;
                        // s = sqrt(1-a^2) (when positive): ds/da = -a/s.
                        //
                        // CLIPPED, not merely guarded. The guard alone only skips s == 0; it leaves
                        // -a/s unbounded either side of the threshold, so an a_t that lands a hair
                        // below 1 (which the Griffin initialization makes ordinary: Section 2.4
                        // samples a^c in [0.9, 0.999], so a is ~0.987-0.9999 by construction) yields
                        // a derivative of ~1e11 and overflows the whole backward pass to NaN.
                        //
                        // RecurrentGemma, Section 2: "when backpropagating through the square root
                        // operation in the recurrent layers, we always clip the derivative to a
                        // maximum value of 1000 for stability."
                        double dA = dh * hPrev;
                        if (s > 1e-12)
                        {
                            double dSqrt = -a / s;
                            if (dSqrt > SqrtDerivativeClip) dSqrt = SqrtDerivativeClip;
                            else if (dSqrt < -SqrtDerivativeClip) dSqrt = -SqrtDerivativeClip;
                            dA += dS * dSqrt;
                        }

                        // a = r * base.
                        dR[off + c] += dA * bd;
                        dBase[c] += dA * R[off + c];

                        // Adjoint to previous step: d(h_{t-1}) = dh * a.
                        dHc = dh * a;
                    }
                }
                }
                finally
                {
                    pool.Return(hTrajC);
                }
            });
        }

        // base = sigmoid(-decay): d(base)/d(decay) = -base*(1-base).
        for (int c = 0; c < recDim; c++)
            dDecay[c] += dBase[c] * (-baseDecay[c] * (1.0 - baseDecay[c]));
        }
        finally
        {
            pool.Return(baseDecay);
            pool.Return(dBase);
        }
    }

    // ── Generic-T path ───────────────────────────────────────────────────────────────────
    private static void RgLruForwardGeneric<T>(
        T[] V, T[] R, T[] I, T[] decay, T[] outp, int batch, int seqLen, int recDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var pool = ArrayPool<T>.Shared;
#if NETCOREAPP2_1_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        bool clear = RuntimeHelpers.IsReferenceOrContainsReferences<T>();
#else
        bool clear = !typeof(T).IsValueType;
#endif
        T one = ops.One, zero = ops.Zero;
        var baseDecay = pool.Rent(recDim);
        try
        {
        for (int c = 0; c < recDim; c++) baseDecay[c] = SigGeneric(ops, ops.Negate(decay[c]));

        // Channel-parallel with b outer; per-channel local scalar state. See RgLruForwardDouble.
        for (int b = 0; b < batch; b++)
        {
            int bb = b;
            CpuParallelSettings.ParallelForChunks(recDim, RgLruChannelGrain, (cStart, cCount) =>
            {
                int cEnd = cStart + cCount;
                for (int c = cStart; c < cEnd; c++)
                {
                    T hc = zero;
                    T bdc = baseDecay[c];
                    for (int t = 0; t < seqLen; t++)
                    {
                        int off = (bb * seqLen + t) * recDim;
                        T a = ops.Multiply(R[off + c], bdc);
                        T oneMinus = ops.Subtract(one, ops.Multiply(a, a));
                        T s = ops.GreaterThan(oneMinus, zero) ? ops.Sqrt(oneMinus) : zero;
                        hc = ops.Add(ops.Multiply(a, hc), ops.Multiply(s, ops.Multiply(I[off + c], V[off + c])));
                        outp[off + c] = hc;
                    }
                }
            });
        }
        }
        finally
        {
            pool.Return(baseDecay, clear);
        }
    }

    private static void RgLruBackwardGeneric<T>(
        T[] dOut, T[] V, T[] R, T[] I, T[] decay,
        T[] dV, T[] dR, T[] dI, T[] dDecay, int batch, int seqLen, int recDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        T one = ops.One, zero = ops.Zero;
        T tiny = ops.FromDouble(1e-12);
        var pool = ArrayPool<T>.Shared;
#if NETCOREAPP2_1_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        bool clear = RuntimeHelpers.IsReferenceOrContainsReferences<T>();
#else
        bool clear = !typeof(T).IsValueType;
#endif
        T clipHi = ops.FromDouble(SqrtDerivativeClip);
        T clipLo = ops.FromDouble(-SqrtDerivativeClip);
        var baseDecay = pool.Rent(recDim);
        var dBase = pool.Rent(recDim);
        try
        {
        for (int c = 0; c < recDim; c++) baseDecay[c] = SigGeneric(ops, ops.Negate(decay[c]));
        for (int c = 0; c < recDim; c++) dBase[c] = zero;

        // Channel-parallel with b outer; per-channel local scalar state + private trajectory. See double.
        for (int b = 0; b < batch; b++)
        {
            int bb = b;
            CpuParallelSettings.ParallelForChunks(recDim, RgLruChannelGrain, (cStart, cCount) =>
            {
                var hTrajC = pool.Rent(seqLen);
                try
                {
                int cEnd = cStart + cCount;
                for (int c = cStart; c < cEnd; c++)
                {
                    T bd = baseDecay[c];

                    T hc = zero;
                    for (int t = 0; t < seqLen; t++)
                    {
                        int off = (bb * seqLen + t) * recDim;
                        T a = ops.Multiply(R[off + c], bd);
                        T oneMinus = ops.Subtract(one, ops.Multiply(a, a));
                        T s = ops.GreaterThan(oneMinus, zero) ? ops.Sqrt(oneMinus) : zero;
                        hc = ops.Add(ops.Multiply(a, hc), ops.Multiply(s, ops.Multiply(I[off + c], V[off + c])));
                        hTrajC[t] = hc;
                    }

                    T dHc = zero;
                    for (int t = seqLen - 1; t >= 0; t--)
                    {
                        int off = (bb * seqLen + t) * recDim;
                        T a = ops.Multiply(R[off + c], bd);
                        T oneMinus = ops.Subtract(one, ops.Multiply(a, a));
                        T s = ops.GreaterThan(oneMinus, zero) ? ops.Sqrt(oneMinus) : zero;
                        T iv = ops.Multiply(I[off + c], V[off + c]);
                        T hPrev = t > 0 ? hTrajC[t - 1] : zero;

                        T dh = ops.Add(dHc, dOut[off + c]);
                        T dG = ops.Multiply(dh, s);
                        dI[off + c] = ops.Add(dI[off + c], ops.Multiply(dG, V[off + c]));
                        dV[off + c] = ops.Add(dV[off + c], ops.Multiply(dG, I[off + c]));

                        T dS = ops.Multiply(dh, iv);
                        T dA = ops.Multiply(dh, hPrev);
                        if (ops.GreaterThan(s, tiny))
                        {
                            // Same clip as the double path above (RecurrentGemma, Section 2).
                            T dSqrt = ops.Divide(ops.Negate(a), s);
                            if (ops.GreaterThan(dSqrt, clipHi)) dSqrt = clipHi;
                            else if (ops.LessThan(dSqrt, clipLo)) dSqrt = clipLo;
                            dA = ops.Add(dA, ops.Multiply(dS, dSqrt));
                        }

                        dR[off + c] = ops.Add(dR[off + c], ops.Multiply(dA, bd));
                        dBase[c] = ops.Add(dBase[c], ops.Multiply(dA, R[off + c]));

                        dHc = ops.Multiply(dh, a);
                    }
                }
                }
                finally
                {
                    pool.Return(hTrajC, clear);
                }
            });
        }

        for (int c = 0; c < recDim; c++)
            dDecay[c] = ops.Add(dDecay[c],
                ops.Multiply(dBase[c], ops.Negate(ops.Multiply(baseDecay[c], ops.Subtract(one, baseDecay[c])))));
        }
        finally
        {
            pool.Return(baseDecay, clear);
            pool.Return(dBase, clear);
        }
    }

    private static void RgLruScanBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var value = inputs[0];
        var recGate = inputs[1];
        var inpGate = inputs[2];
        var decay = inputs[3];

        // Under create-graph the gradient must itself be differentiable: differentiate the scan written as recorded
        // ops. Its square root's derivative is the exact one; the kernel below clips it at ±1000 (RecurrentGemma).
        if (BackwardFunctions<T>.CreatesGraph && RgLruScanBackwardCreateGraph<T>(gradOutput, inputs, engine, grads, value, recGate, inpGate, decay))
            return;

        int batch = value.Shape[0];
        int seqLen = value.Shape[1];
        int recDim = value.Shape[2];

        var dV = new Tensor<T>(new[] { batch, seqLen, recDim });
        var dR = new Tensor<T>(new[] { batch, seqLen, recDim });
        var dI = new Tensor<T>(new[] { batch, seqLen, recDim });
        var dDecay = new Tensor<T>(ShapeOf(decay));

        if (typeof(T) == typeof(double))
        {
            RgLruBackwardDouble(
                (double[])(object)gradOutput.GetDataArray()!,
                (double[])(object)value.GetDataArray()!, (double[])(object)recGate.GetDataArray()!,
                (double[])(object)inpGate.GetDataArray()!, (double[])(object)decay.GetDataArray()!,
                (double[])(object)dV.GetDataArray()!, (double[])(object)dR.GetDataArray()!,
                (double[])(object)dI.GetDataArray()!, (double[])(object)dDecay.GetDataArray()!,
                batch, seqLen, recDim);
        }
        else
        {
            RgLruBackwardGeneric<T>(
                gradOutput.GetDataArray()!,
                value.GetDataArray()!, recGate.GetDataArray()!, inpGate.GetDataArray()!,
                decay.GetDataArray()!,
                dV.GetDataArray()!, dR.GetDataArray()!, dI.GetDataArray()!, dDecay.GetDataArray()!,
                batch, seqLen, recDim);
        }

        if (DifferentiableOps.IsGradientRequired(value)) DifferentiableOps.AccumulateGrad(grads, value, dV, engine);
        if (DifferentiableOps.IsGradientRequired(recGate)) DifferentiableOps.AccumulateGrad(grads, recGate, dR, engine);
        if (DifferentiableOps.IsGradientRequired(inpGate)) DifferentiableOps.AccumulateGrad(grads, inpGate, dI, engine);
        if (DifferentiableOps.IsGradientRequired(decay)) DifferentiableOps.AccumulateGrad(grads, decay, dDecay, engine);
    }

    // The create-graph path of RgLruScanBackward, kept out of it so its first-order path allocates no closure.
    private static bool RgLruScanBackwardCreateGraph<T>(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> value,
            Tensor<T> recGate,
            Tensor<T> inpGate,
            Tensor<T> decay)
        => BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => RgLruComposite(e, value, recGate, inpGate, decay));

    // The RG-LRU scan as recorded ops: a_t = r_t ⊙ sigmoid(-decay), h_t = a_t ⊙ h_{t-1} + sqrt(max(1 - a_t², 0)) ⊙ i_t ⊙ v_t,
    // with the square root differentiated as the kernel differentiates it (see RgLruInputScale).
    private static Tensor<T> RgLruComposite<T>(IEngine e, Tensor<T> value, Tensor<T> recGate, Tensor<T> inpGate, Tensor<T> decay)
    {
        int batch = value.Shape[0], seqLen = value.Shape[1], recDim = value.Shape[2];
        var baseDecay = RecordedOps<T>.R(e, e.TensorSigmoid(e.TensorNegate(RecordedOps<T>.R(e, decay, recDim))), 1, recDim);
        Tensor<T> h = RecordedOps<T>.Zeros(batch, recDim);
        var ys = new List<Tensor<T>>(seqLen);
        for (int t = 0; t < seqLen; t++)
        {
            var a = RecordedOps<T>.Mul(e, RecordedOps<T>.At(e, recGate, 1, t), baseDecay);
            var s = RgLruInputScale(e, a);
            var drive = e.TensorMultiply(RecordedOps<T>.At(e, inpGate, 1, t), RecordedOps<T>.At(e, value, 1, t));
            h = e.TensorAdd(RecordedOps<T>.Mul(e, a, h), e.TensorMultiply(s, drive));
            ys.Add(h);
        }
        return RecordedOps<T>.Stack(e, ys, 1);
    }

    // s = sqrt(max(0, 1 - a²)) carrying the kernel's derivative ds/da = clip(-a/s, ±SqrtDerivativeClip) where s > 0 and
    // 0 elsewhere (RecurrentGemma clips it for stability; -a/s diverges as a → 1). The create-graph composite must
    // differentiate the same function the fast backward does, so the clipped derivative is this node's backward, built
    // from recorded ops so its own derivative (the clip's mask times d(-a/s)/da) follows.
    private static Tensor<T> RgLruInputScale<T>(IEngine e, Tensor<T> a)
    {
        Tensor<T> s;
        using (new NoGradScope<T>())
            s = e.TensorSqrt(e.ReLU(RecordedOps<T>.Shift(e, e.TensorNegate(e.TensorMultiply(a, a)), 1.0)));
        DifferentiableOps.RecordUnary("RgLruInputScale", s, a, RgLruInputScaleBackward);
        return s;
    }

    private static void RgLruInputScaleBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var a = inputs[0];
        Tensor<T> positive;
        using (new NoGradScope<T>()) positive = engine.TensorGreaterThan(output, ops.Zero);
        // s where positive, 1 elsewhere (the masked lanes' quotient is discarded; this keeps it finite).
        var safe = engine.TensorAdd(output, BackwardFunctions<T>.OneMinus(engine, positive));
        var slope = engine.TensorClamp(engine.TensorNegate(engine.TensorDivide(a, safe)),
            ops.FromDouble(-SqrtDerivativeClip), ops.FromDouble(SqrtDerivativeClip));
        DifferentiableOps.AccumulateGrad(grads, a, engine.TensorMultiply(gradOutput, engine.TensorMultiply(positive, slope)), engine);
    }
}
