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
    /// Fused Gated Linear Attention (GLA) recurrence over a whole sequence in a SINGLE op
    /// (forward + custom autodiff backward), replacing the per-element detached scalar loop the
    /// decomposed <c>GatedLinearAttentionLayer</c> ran — which was both slow (per-element index-array
    /// allocations) and DETACHED from the autodiff tape (so the q/k/v/gate weights received no gradient
    /// through the recurrence; issue ooples/AiDotNet#1464). Per head (modelDim split into
    /// <paramref name="numHeads"/> blocks of headDim, keyDim = headDim), with matrix state S[di,ki] = 0
    /// and a scalar-per-head gate g_t = gate[..., headStart]:
    /// <code>
    ///   S_t[di,ki] = g_t * S_{t-1}[di,ki] + V_t[di] * K_t[ki]
    ///   O_t[di]    = sum_ki S_t[di,ki] * Q_t[ki]   (query contracts the key dim, output is the value dim)
    /// </code>
    /// Records one tape node whose backward is the exact BPTT adjoint, so it is differentiable under an
    /// active <c>GradientTape</c>. Inputs are the already-projected q/k/v streams plus a
    /// scalar-per-head gate; the gate is the post-sigmoid value (the layer's sigmoid records
    /// its own tape node).
    /// </summary>
    /// <param name="qProj">Query projection [batch, seqLen, modelDim].</param>
    /// <param name="kProj">Key projection [batch, seqLen, modelDim].</param>
    /// <param name="vProj">Value projection [batch, seqLen, modelDim].</param>
    /// <param name="gate">Post-sigmoid scalar-per-head gate [batch, seqLen, numHeads].</param>
    /// <param name="numHeads">Number of heads; modelDim must be divisible by it.</param>
    /// <returns>The attention output [batch, seqLen, modelDim].</returns>
    public virtual Tensor<T> GlaScanForward<T>(
        Tensor<T> qProj, Tensor<T> kProj, Tensor<T> vProj, Tensor<T> gate, int numHeads)
    {
        if (qProj is null) throw new ArgumentNullException(nameof(qProj));
        if (kProj is null) throw new ArgumentNullException(nameof(kProj));
        if (vProj is null) throw new ArgumentNullException(nameof(vProj));
        if (gate is null) throw new ArgumentNullException(nameof(gate));
        if (numHeads < 1) throw new ArgumentOutOfRangeException(nameof(numHeads));
        if (qProj.Rank != 3)
            throw new ArgumentException($"GlaScanForward expects rank-3 inputs [batch, seqLen, modelDim]; got rank {qProj.Rank}.", nameof(qProj));

        int batch = qProj.Shape[0];
        int seqLen = qProj.Shape[1];
        int modelDim = qProj.Shape[2];
        if (modelDim % numHeads != 0)
            throw new ArgumentException($"modelDim ({modelDim}) must be divisible by numHeads ({numHeads}).", nameof(numHeads));
        int headDim = modelDim / numHeads;
        EnsureSameShape(qProj, kProj, nameof(kProj));
        EnsureSameShape(qProj, vProj, nameof(vProj));
        // Gate is scalar-per-head: [batch, seqLen, numHeads], not the full modelDim.
        if (gate.Rank != 3 || gate.Shape[0] != batch || gate.Shape[1] != seqLen || gate.Shape[2] != numHeads)
            throw new ArgumentException($"gate must be [batch={batch}, seqLen={seqLen}, numHeads={numHeads}].", nameof(gate));

        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
        {
            var capturedQ = qProj;
            var capturedK = kProj;
            var capturedV = vProj;
            var capturedGate = gate;
            int capturedNumHeads = numHeads;
            return scope.RecordVariadic(
                LazyNodeType.Custom,
                "GlaScan",
                new[] { qProj, kProj, vProj, gate },
                new[] { batch, seqLen, modelDim },
                (eng, output) =>
                {
                    if (eng.TryGet<DirectGpuTensorEngine>(out var gpu)
                        && gpu.TryGlaScanForwardInto(output, capturedQ, capturedK, capturedV, capturedGate, capturedNumHeads))
                    {
                        return;
                    }

                    var result = eng.GlaScanForward(
                        capturedQ, capturedK, capturedV, capturedGate, capturedNumHeads);
                    DirectGpuTensorEngine.CopyResultInto(eng, result, output);
                },
                GlaScanBackward<T>,
                new object[] { numHeads });
        }

        var output = new Tensor<T>(new[] { batch, seqLen, modelDim });

        if (typeof(T) == typeof(double))
        {
            GlaForwardDouble(
                (double[])(object)qProj.GetDataArray()!, (double[])(object)kProj.GetDataArray()!,
                (double[])(object)vProj.GetDataArray()!, (double[])(object)gate.GetDataArray()!,
                (double[])(object)output.GetDataArray()!, batch, seqLen, modelDim, numHeads, headDim);
        }
#if NET5_0_OR_GREATER
        else if (typeof(T) == typeof(float))
        {
            GlaForwardFloat(
                (float[])(object)qProj.GetDataArray()!, (float[])(object)kProj.GetDataArray()!,
                (float[])(object)vProj.GetDataArray()!, (float[])(object)gate.GetDataArray()!,
                (float[])(object)output.GetDataArray()!, batch, seqLen, modelDim, numHeads, headDim);
        }
#endif
        else
        {
            GlaForwardGeneric<T>(
                qProj.GetDataArray()!, kProj.GetDataArray()!, vProj.GetDataArray()!, gate.GetDataArray()!,
                output.GetDataArray()!, batch, seqLen, modelDim, numHeads, headDim);
        }

        if (DifferentiableOps.IsRecording<T>())
        {
            DifferentiableOps.RecordIfActive<T>(
                "GlaScan", output,
                new[] { qProj, kProj, vProj, gate },
                GlaScanBackward<T>,
                savedState: new object[] { numHeads });
        }

        return output;
    }

    // ── Double fast path ─────────────────────────────────────────────────────────────────
    [MethodImpl(Hot)]
    private static void GlaForwardDouble(
        double[] Q, double[] K, double[] V, double[] G, double[] outp,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        int hh = headDim * headDim;
        // Every (batch, head) pair is fully independent (private state S, disjoint output region), so the
        // combined (b*numHeads) axis is embarrassingly parallel with no cross-channel reduction.
        var pool = ArrayPool<double>.Shared;
        CpuParallelSettings.ParallelForChunks(batch * numHeads, GlaBhGrain, [MethodImpl(Hot)] (bhStart, bhCount) =>
        {
            var S = pool.Rent(hh);
            try
            {
            int bhEnd = bhStart + bhCount;
            for (int bh = bhStart; bh < bhEnd; bh++)
            {
                int b = bh / numHeads;
                int h = bh % numHeads;
                Array.Clear(S, 0, hh);
                int hOff = h * headDim;
                for (int t = 0; t < seqLen; t++)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    double g = G[(b * seqLen + t) * numHeads + h];
                    for (int di = 0; di < headDim; di++)
                    {
                        double vv = V[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            S[srow + ki] = g * S[srow + ki] + K[baseOff + ki] * vv;
                    }
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        double o = 0.0;
                        for (int ki = 0; ki < headDim; ki++)
                            o += S[srow + ki] * Q[baseOff + ki];
                        outp[baseOff + di] = o;
                    }
                }
            }
            }
            finally
            {
                pool.Return(S);
            }
        });
    }

    /// <summary>
    /// Minimum (batch*head) units per parallel chunk for the head-parallel scan kernels. Each unit owns a
    /// private state and disjoint output/gradient regions, so parallelization is fully lock-free.
    /// </summary>
    private const int GlaBhGrain = 1;

    [MethodImpl(Hot)]
    private static void GlaBackwardDouble(
        double[] dOut, double[] Q, double[] K, double[] V, double[] G,
        double[] dQ, double[] dK, double[] dV, double[] dG,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        int hh = headDim * headDim;
        // Each (batch, head) pair is fully independent: dQ/dK/dV are indexed by an offset that already
        // includes the head, dG by (b,t,h), and S/Straj/dS are per-pair scratch. Parallelize lock-free
        // over the combined (b*numHeads) axis with per-chunk private scratch buffers.
        var pool = ArrayPool<double>.Shared;
        int trajLen = seqLen * hh;
        CpuParallelSettings.ParallelForChunks(batch * numHeads, GlaBhGrain, [MethodImpl(Hot)] (bhStart, bhCount) =>
        {
            var Straj = pool.Rent(trajLen);
            var S = pool.Rent(hh);
            var dS = pool.Rent(hh);
            try
            {
            int bhEnd = bhStart + bhCount;
            for (int bh = bhStart; bh < bhEnd; bh++)
            {
                int b = bh / numHeads;
                int h = bh % numHeads;
                int hOff = h * headDim;

                // Forward recompute, saving the post-update state trajectory.
                Array.Clear(S, 0, hh);
                for (int t = 0; t < seqLen; t++)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    double g = G[(b * seqLen + t) * numHeads + h];
                    for (int di = 0; di < headDim; di++)
                    {
                        double vv = V[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            S[srow + ki] = g * S[srow + ki] + K[baseOff + ki] * vv;
                    }
                    Array.Copy(S, 0, Straj, t * hh, hh);
                }

                // Reverse sweep.
                Array.Clear(dS, 0, hh);
                for (int t = seqLen - 1; t >= 0; t--)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gOff = (b * seqLen + t) * numHeads + h;
                    int stOff = t * hh;
                    int sprevOff = (t - 1) * hh;
                    double g = G[gOff];

                    // Output backward: O[di] = sum_ki S_t[di,ki]*Q[ki].
                    for (int di = 0; di < headDim; di++)
                    {
                        double dOutVal = dOut[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            double sval = Straj[stOff + srow + ki];
                            dQ[baseOff + ki] += dOutVal * sval;
                            dS[srow + ki] += dOutVal * Q[baseOff + ki];
                        }
                    }

                    // State-update backward: S_t[di,ki] = g*S_{t-1}[di,ki] + K[ki]*V[di].
                    double dg = 0.0;
                    for (int di = 0; di < headDim; di++)
                    {
                        double vv = V[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            double dStv = dS[srow + ki];
                            double sprev = t > 0 ? Straj[sprevOff + srow + ki] : 0.0;
                            dg += dStv * sprev;
                            dK[baseOff + ki] += dStv * vv;
                            dV[baseOff + di] += dStv * K[baseOff + ki];
                        }
                    }
                    dG[gOff] += dg; // scalar-per-head gate [batch, seqLen, numHeads]

                    // Propagate adjoint to the previous step: dS_{t-1} = g * dS_t.
                    for (int i = 0; i < hh; i++) dS[i] *= g;
                }
            }
            }
            finally
            {
                pool.Return(Straj);
                pool.Return(S);
                pool.Return(dS);
            }
        });
    }

#if NET5_0_OR_GREATER
    // ── Float SIMD path ─────────────────────────────────────────────────────────────────
    // The generic path ran float through INumericOperations<T> per multiply-add and allocated the seqLen x hd^2
    // trajectory per chunk. Here each state row is processed with Vector<float>, and the trajectory lives in
    // thread-static scratch that the forward recompute writes in place (S_t = g * S_{t-1} + v k^T straight into
    // slot t), so there is no state copy per step.

    [ThreadStatic] private static float[]? t_glaState;

    private static float[] GlaScratch(ref float[]? slot, int length)
    {
        var a = slot;
        if (a is null || a.Length < length) slot = a = new float[length];
        return a;
    }

    /// <summary>r[i] = g * prev[i] + s * x[i]; a null <paramref name="prev"/> is a zero state.</summary>
    private static unsafe void GlaDecayAxpy(float* r, float* prev, float g, float s, float* x, int n)
    {
        int w = System.Numerics.Vector<float>.Count, i = 0;
        var vs = new System.Numerics.Vector<float>(s);
        if (prev is null)
        {
            for (; i + w <= n; i += w)
                System.Runtime.CompilerServices.Unsafe.WriteUnaligned(r + i,
                    vs * System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(x + i));
            for (; i < n; i++) r[i] = s * x[i];
            return;
        }
        var vg = new System.Numerics.Vector<float>(g);
        for (; i + w <= n; i += w)
            System.Runtime.CompilerServices.Unsafe.WriteUnaligned(r + i,
                vg * System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(prev + i)
                + vs * System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(x + i));
        for (; i < n; i++) r[i] = g * prev[i] + s * x[i];
    }

    private static unsafe float GlaDot(float* a, float* b, int n)
    {
        int w = System.Numerics.Vector<float>.Count, i = 0;
        var acc = System.Numerics.Vector<float>.Zero;
        for (; i + w <= n; i += w)
            acc += System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(a + i)
                 * System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(b + i);
        float s = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
        for (; i < n; i++) s += a[i] * b[i];
        return s;
    }

    /// <summary>y[i] += s * x[i].</summary>
    private static unsafe void GlaAxpy(float* y, float s, float* x, int n)
    {
        int w = System.Numerics.Vector<float>.Count, i = 0;
        var vs = new System.Numerics.Vector<float>(s);
        for (; i + w <= n; i += w)
            System.Runtime.CompilerServices.Unsafe.WriteUnaligned(y + i,
                System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(y + i)
                + vs * System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(x + i));
        for (; i < n; i++) y[i] += s * x[i];
    }

    private static unsafe void GlaForwardFloat(
        float[] Q, float[] K, float[] V, float[] G, float[] outp,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        int hh = headDim * headDim;
        CpuParallelSettings.ParallelForChunks(batch * numHeads, GlaBhGrain, (bhStart, bhCount) =>
        {
            var sArr = GlaScratch(ref t_glaState, hh);
            fixed (float* S = sArr, q = Q, k = K, v = V, o = outp)
            {
                for (int bh = bhStart; bh < bhStart + bhCount; bh++)
                {
                    int b = bh / numHeads, h = bh % numHeads, hOff = h * headDim;
                    for (int t = 0; t < seqLen; t++)
                    {
                        int baseOff = (b * seqLen + t) * modelDim + hOff;
                        float g = G[(b * seqLen + t) * numHeads + h];
                        for (int di = 0; di < headDim; di++)
                        {
                            float* row = S + di * headDim;
                            GlaDecayAxpy(row, t == 0 ? null : row, g, v[baseOff + di], k + baseOff, headDim);
                            o[baseOff + di] = GlaDot(row, q + baseOff, headDim);
                        }
                    }
                }
            }
        });
    }

    private static unsafe void GlaBackwardFloat(
        float[] dOut, float[] Q, float[] K, float[] V, float[] G,
        float[] dQ, float[] dK, float[] dV, float[] dG,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        int hh = headDim * headDim;
        CpuParallelSettings.ParallelForChunks(batch * numHeads, GlaBhGrain, (bhStart, bhCount) =>
        {
            // The trajectory is seqLen * headDim^2 floats (256 MB at seqLen 4096, headDim 128). Rented per chunk, not
            // cached per thread: a thread-static copy on every pool worker kept the peak pinned for the process.
            // Every element is written by the forward sweep below before the backward sweep reads it.
            var trajArr = System.Buffers.ArrayPool<float>.Shared.Rent(seqLen * hh);
            var dSArr = GlaScratch(ref t_glaState, hh);
            try
            {
                fixed (float* traj = trajArr, dS = dSArr, q = Q, k = K, v = V, dO = dOut, dq = dQ, dk = dK, dv = dV)
                {
                    for (int bh = bhStart; bh < bhStart + bhCount; bh++)
                    {
                        int b = bh / numHeads, h = bh % numHeads, hOff = h * headDim;

                        // Forward recompute: S_t written straight into its trajectory slot.
                        for (int t = 0; t < seqLen; t++)
                        {
                            int baseOff = (b * seqLen + t) * modelDim + hOff;
                            float g = G[(b * seqLen + t) * numHeads + h];
                            float* st = traj + (long)t * hh;
                            float* sp = t == 0 ? null : st - hh;
                            for (int di = 0; di < headDim; di++)
                                GlaDecayAxpy(st + di * headDim, sp is null ? null : sp + di * headDim, g, v[baseOff + di], k + baseOff, headDim);
                        }

                        // Reverse sweep, one fused pass per state row (rows are independent within a step):
                        //   dS_row += dOut[di] * Q            output backward
                        //   dQ     += dOut[di] * S_t row
                        //   dK     += V[di] * dS_row;  dV[di] += <dS_row, K>;  dg += <dS_row, S_{t-1} row>
                        //   dS_row *= g                        adjoint carried to step t-1
                        new Span<float>(dS, hh).Clear();
                        for (int t = seqLen - 1; t >= 0; t--)
                        {
                            int baseOff = (b * seqLen + t) * modelDim + hOff;
                            int gOff = (b * seqLen + t) * numHeads + h;
                            float g = G[gOff];
                            float* st = traj + (long)t * hh;
                            float* sp = t == 0 ? null : st - hh;
                            float dg = 0f;
                            for (int di = 0; di < headDim; di++)
                            {
                                float* dRow = dS + di * headDim;
                                float dov = dO[baseOff + di];
                                GlaAxpy(dRow, dov, q + baseOff, headDim);
                                GlaAxpy(dq + baseOff, dov, st + di * headDim, headDim);
                                GlaAxpy(dk + baseOff, v[baseOff + di], dRow, headDim);
                                dv[baseOff + di] += GlaDot(dRow, k + baseOff, headDim);
                                if (sp is not null) dg += GlaDot(dRow, sp + di * headDim, headDim);
                                GlaDecayAxpy(dRow, null, 0f, g, dRow, headDim);
                            }
                            dG[gOff] += dg;
                        }
                    }
                }
            }
            finally
            {
                System.Buffers.ArrayPool<float>.Shared.Return(trajArr);
            }
        });
    }
#endif

    // ── Generic-T path ───────────────────────────────────────────────────────────────────
    private static void GlaForwardGeneric<T>(
        T[] Q, T[] K, T[] V, T[] G, T[] outp,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int hh = headDim * headDim;
        // Parallelize lock-free over the independent (b*numHeads) axis; see the double path.
        var pool = ArrayPool<T>.Shared;
#if NETCOREAPP2_1_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        bool clear = RuntimeHelpers.IsReferenceOrContainsReferences<T>();
#else
        bool clear = !typeof(T).IsValueType;
#endif
        CpuParallelSettings.ParallelForChunks(batch * numHeads, GlaBhGrain, (bhStart, bhCount) =>
        {
            var S = pool.Rent(hh);
            try
            {
            int bhEnd = bhStart + bhCount;
            for (int bh = bhStart; bh < bhEnd; bh++)
            {
                int b = bh / numHeads;
                int h = bh % numHeads;
                for (int i = 0; i < hh; i++) S[i] = ops.Zero;
                int hOff = h * headDim;
                for (int t = 0; t < seqLen; t++)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    T g = G[(b * seqLen + t) * numHeads + h];
                    for (int di = 0; di < headDim; di++)
                    {
                        T vv = V[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            S[srow + ki] = ops.Add(ops.Multiply(g, S[srow + ki]), ops.Multiply(K[baseOff + ki], vv));
                    }
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        T o = ops.Zero;
                        for (int ki = 0; ki < headDim; ki++)
                            o = ops.Add(o, ops.Multiply(S[srow + ki], Q[baseOff + ki]));
                        outp[baseOff + di] = o;
                    }
                }
            }
            }
            finally
            {
                pool.Return(S, clear);
            }
        });
    }

    private static void GlaBackwardGeneric<T>(
        T[] dOut, T[] Q, T[] K, T[] V, T[] G,
        T[] dQ, T[] dK, T[] dV, T[] dG,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int hh = headDim * headDim;
        // Parallelize lock-free over the independent (b*numHeads) axis with per-chunk scratch; see double path.
        var pool = ArrayPool<T>.Shared;
#if NETCOREAPP2_1_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        bool clear = RuntimeHelpers.IsReferenceOrContainsReferences<T>();
#else
        bool clear = !typeof(T).IsValueType;
#endif
        int trajLen = seqLen * hh;
        CpuParallelSettings.ParallelForChunks(batch * numHeads, GlaBhGrain, (bhStart, bhCount) =>
        {
            var Straj = pool.Rent(trajLen);
            var S = pool.Rent(hh);
            var dS = pool.Rent(hh);
            try
            {
            int bhEnd = bhStart + bhCount;
            for (int bh = bhStart; bh < bhEnd; bh++)
            {
                int b = bh / numHeads;
                int h = bh % numHeads;
                int hOff = h * headDim;
                for (int i = 0; i < hh; i++) S[i] = ops.Zero;
                for (int t = 0; t < seqLen; t++)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    T g = G[(b * seqLen + t) * numHeads + h];
                    for (int di = 0; di < headDim; di++)
                    {
                        T vv = V[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            S[srow + ki] = ops.Add(ops.Multiply(g, S[srow + ki]), ops.Multiply(K[baseOff + ki], vv));
                    }
                    Array.Copy(S, 0, Straj, t * hh, hh);
                }

                for (int i = 0; i < hh; i++) dS[i] = ops.Zero;
                for (int t = seqLen - 1; t >= 0; t--)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gOff = (b * seqLen + t) * numHeads + h;
                    int stOff = t * hh;
                    int sprevOff = (t - 1) * hh;
                    T g = G[gOff];

                    for (int di = 0; di < headDim; di++)
                    {
                        T dOutVal = dOut[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            T sval = Straj[stOff + srow + ki];
                            dQ[baseOff + ki] = ops.Add(dQ[baseOff + ki], ops.Multiply(dOutVal, sval));
                            dS[srow + ki] = ops.Add(dS[srow + ki], ops.Multiply(dOutVal, Q[baseOff + ki]));
                        }
                    }

                    T dg = ops.Zero;
                    for (int di = 0; di < headDim; di++)
                    {
                        T vv = V[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            T dStv = dS[srow + ki];
                            T sprev = t > 0 ? Straj[sprevOff + srow + ki] : ops.Zero;
                            dg = ops.Add(dg, ops.Multiply(dStv, sprev));
                            dK[baseOff + ki] = ops.Add(dK[baseOff + ki], ops.Multiply(dStv, vv));
                            dV[baseOff + di] = ops.Add(dV[baseOff + di], ops.Multiply(dStv, K[baseOff + ki]));
                        }
                    }
                    dG[gOff] = ops.Add(dG[gOff], dg);

                    for (int i = 0; i < hh; i++) dS[i] = ops.Multiply(dS[i], g);
                }
            }
            }
            finally
            {
                pool.Return(Straj, clear);
                pool.Return(S, clear);
                pool.Return(dS, clear);
            }
        });
    }

    // internal: the GPU engine's GlaScan tape node falls back to this when its device backward is unavailable.
    [MethodImpl(Hot)]
    internal static void GlaScanBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int numHeads = (int)savedState[0];
        // Under create-graph the gradient must itself be differentiable: differentiate the scan written as recorded ops.
        if (BackwardFunctions<T>.CreatesGraph && GlaScanBackwardCreateGraph<T>(gradOutput, inputs, engine, grads, numHeads))
            return;
        // Device backward on the GPU engine. A compiled plan records this function from the CPU base (GraphMode)
        // and replays it on the GPU engine, so it ran the managed BPTT recurrence with host copies around it on
        // every compiled GPU step.
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu) && gpu.GlaScanBackwardGpu(gradOutput, inputs, numHeads) is { } gpuGrads)
        {
            for (int i = 0; i < 4; i++)
                DifferentiableOps.AccumulateGrad(grads, inputs[i], gpuGrads[i], engine);
            return;
        }
        var qProj = inputs[0];
        var kProj = inputs[1];
        var vProj = inputs[2];
        var gate = inputs[3];

        int batch = qProj.Shape[0];
        int seqLen = qProj.Shape[1];
        int modelDim = qProj.Shape[2];
        int headDim = modelDim / numHeads;

        var dQ = new Tensor<T>(new[] { batch, seqLen, modelDim });
        var dK = new Tensor<T>(new[] { batch, seqLen, modelDim });
        var dV = new Tensor<T>(new[] { batch, seqLen, modelDim });
        var dG = new Tensor<T>(new[] { batch, seqLen, numHeads }); // scalar-per-head gate

        if (typeof(T) == typeof(double))
        {
            GlaBackwardDouble(
                (double[])(object)gradOutput.GetDataArray()!,
                (double[])(object)qProj.GetDataArray()!, (double[])(object)kProj.GetDataArray()!,
                (double[])(object)vProj.GetDataArray()!, (double[])(object)gate.GetDataArray()!,
                (double[])(object)dQ.GetDataArray()!, (double[])(object)dK.GetDataArray()!,
                (double[])(object)dV.GetDataArray()!, (double[])(object)dG.GetDataArray()!,
                batch, seqLen, modelDim, numHeads, headDim);
        }
#if NET5_0_OR_GREATER
        else if (typeof(T) == typeof(float))
        {
            GlaBackwardFloat(
                (float[])(object)gradOutput.GetDataArray()!,
                (float[])(object)qProj.GetDataArray()!, (float[])(object)kProj.GetDataArray()!,
                (float[])(object)vProj.GetDataArray()!, (float[])(object)gate.GetDataArray()!,
                (float[])(object)dQ.GetDataArray()!, (float[])(object)dK.GetDataArray()!,
                (float[])(object)dV.GetDataArray()!, (float[])(object)dG.GetDataArray()!,
                batch, seqLen, modelDim, numHeads, headDim);
        }
#endif
        else
        {
            GlaBackwardGeneric<T>(
                gradOutput.GetDataArray()!,
                qProj.GetDataArray()!, kProj.GetDataArray()!, vProj.GetDataArray()!, gate.GetDataArray()!,
                dQ.GetDataArray()!, dK.GetDataArray()!, dV.GetDataArray()!, dG.GetDataArray()!,
                batch, seqLen, modelDim, numHeads, headDim);
        }

        if (DifferentiableOps.IsGradientRequired(qProj)) DifferentiableOps.AccumulateGrad(grads, qProj, dQ, engine);
        if (DifferentiableOps.IsGradientRequired(kProj)) DifferentiableOps.AccumulateGrad(grads, kProj, dK, engine);
        if (DifferentiableOps.IsGradientRequired(vProj)) DifferentiableOps.AccumulateGrad(grads, vProj, dV, engine);
        if (DifferentiableOps.IsGradientRequired(gate)) DifferentiableOps.AccumulateGrad(grads, gate, dG, engine);
    }

    // The create-graph path of GlaScanBackward, kept out of it so its first-order path allocates no closure.
    private static bool GlaScanBackwardCreateGraph<T>(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int numHeads)
        => BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => GlaScanComposite(e, inputs[0], inputs[1], inputs[2], inputs[3], numHeads));

    // The GLA recurrence as recorded ops, per head: S_t = g_t S_{t-1} + v_t k_tᵀ, o_t = S_t q_t.
    private static Tensor<T> GlaScanComposite<T>(IEngine e, Tensor<T> qProj, Tensor<T> kProj, Tensor<T> vProj,
        Tensor<T> gate, int numHeads)
    {
        int batch = qProj.Shape[0], seqLen = qProj.Shape[1], modelDim = qProj.Shape[2], headDim = modelDim / numHeads;
        Tensor<T> state = RecordedOps<T>.Zeros(batch, numHeads, headDim, headDim);
        var ys = new List<Tensor<T>>(seqLen);
        for (int t = 0; t < seqLen; t++)
        {
            var q = RecordedOps<T>.R(e, RecordedOps<T>.At(e, qProj, 1, t), batch, numHeads, 1, headDim);
            var k = RecordedOps<T>.R(e, RecordedOps<T>.At(e, kProj, 1, t), batch, numHeads, 1, headDim);
            var v = RecordedOps<T>.R(e, RecordedOps<T>.At(e, vProj, 1, t), batch, numHeads, headDim, 1);
            var g = RecordedOps<T>.R(e, RecordedOps<T>.At(e, gate, 1, t), batch, numHeads, 1, 1);
            state = e.TensorAdd(RecordedOps<T>.Mul(e, g, state), RecordedOps<T>.Mul(e, v, k));
            var o = RecordedOps<T>.Sum(e, RecordedOps<T>.Mul(e, state, q), 3, keep: false);   // [B, H, D]
            ys.Add(RecordedOps<T>.R(e, o, batch, modelDim));
        }
        return RecordedOps<T>.Stack(e, ys, 1);
    }
}
