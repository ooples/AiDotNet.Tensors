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
    /// Fused Mamba S6 selective-scan over a whole sequence in a SINGLE op (forward + custom autodiff
    /// backward), replacing the per-timestep tape micro-ops the decomposed
    /// <c>S6Scan.SequentialScanForward</c> loop records — the dominant training cost on Mamba-family
    /// models (issue ooples/AiDotNet#1464). Per the Gu &amp; Dao (2023) selective SSM, for each batch b,
    /// inner channel i, state n, with hidden state h[i,n] = 0:
    /// <code>
    ///   A = -exp(aLog[i,n])
    ///   Abar = exp(delta[b,t,i] * A)                 (ZOH discretization of A)
    ///   Bbar*x = delta[b,t,i] * B[b,t,n] * x[b,t,i]  (Euler discretization of B)
    ///   h[i,n] = Abar * h[i,n] + Bbar*x
    ///   y[b,t,i] = sum_n C[b,t,n] * h[i,n] + D[i] * x[b,t,i]
    /// </code>
    /// The "selective" delta/B/C are input-dependent; A (via aLog) and D are static per-channel. Records
    /// one tape node whose backward is the exact BPTT adjoint (matches the per-timestep result), so it is
    /// differentiable under an active <c>GradientTape</c>.
    /// </summary>
    /// <param name="x">Post-conv/SiLU input [batch, seqLen, innerDim].</param>
    /// <param name="delta">Timestep parameter (post-softplus) [batch, seqLen, innerDim].</param>
    /// <param name="aLog">Log of the (negated) A parameter [innerDim, stateDim]; A = -exp(aLog).</param>
    /// <param name="bParam">Input-dependent B [batch, seqLen, stateDim].</param>
    /// <param name="cParam">Input-dependent C [batch, seqLen, stateDim].</param>
    /// <param name="dParam">Static skip-connection D [innerDim].</param>
    /// <returns>The scan output [batch, seqLen, innerDim].</returns>
    public virtual Tensor<T> MambaSelectiveScanForward<T>(
        Tensor<T> x, Tensor<T> delta, Tensor<T> aLog, Tensor<T> bParam, Tensor<T> cParam, Tensor<T> dParam)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (delta is null) throw new ArgumentNullException(nameof(delta));
        if (aLog is null) throw new ArgumentNullException(nameof(aLog));
        if (bParam is null) throw new ArgumentNullException(nameof(bParam));
        if (cParam is null) throw new ArgumentNullException(nameof(cParam));
        if (dParam is null) throw new ArgumentNullException(nameof(dParam));
        if (x.Rank != 3)
            throw new ArgumentException($"MambaSelectiveScanForward expects rank-3 x [batch, seqLen, innerDim]; got rank {x.Rank}.", nameof(x));
        if (aLog.Rank != 2)
            throw new ArgumentException($"aLog must be rank-2 [innerDim, stateDim]; got rank {aLog.Rank}.", nameof(aLog));

        int batch = x.Shape[0];
        int seqLen = x.Shape[1];
        int innerDim = x.Shape[2];
        int stateDim = aLog.Shape[1];
        if (aLog.Shape[0] != innerDim)
            throw new ArgumentException($"aLog dim0 ({aLog.Shape[0]}) must equal innerDim ({innerDim}).", nameof(aLog));
        EnsureSameShape(x, delta, nameof(delta));
        if (bParam.Rank != 3 || bParam.Shape[0] != batch || bParam.Shape[1] != seqLen || bParam.Shape[2] != stateDim)
            throw new ArgumentException($"bParam must be [batch={batch}, seqLen={seqLen}, stateDim={stateDim}].", nameof(bParam));
        if (cParam.Rank != 3 || cParam.Shape[0] != batch || cParam.Shape[1] != seqLen || cParam.Shape[2] != stateDim)
            throw new ArgumentException($"cParam must be [batch={batch}, seqLen={seqLen}, stateDim={stateDim}].", nameof(cParam));
        if (dParam.Length != innerDim)
            throw new ArgumentException($"dParam length ({dParam.Length}) must equal innerDim ({innerDim}).", nameof(dParam));

        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
        {
            var capturedX = x;
            var capturedDelta = delta;
            var capturedALog = aLog;
            var capturedB = bParam;
            var capturedC = cParam;
            var capturedD = dParam;
            return scope.RecordVariadic(
                LazyNodeType.Custom,
                "MambaSelectiveScan",
                new[] { x, delta, aLog, bParam, cParam, dParam },
                new[] { batch, seqLen, innerDim },
                (eng, output) =>
                {
                    var result = eng.MambaSelectiveScanForward(
                        capturedX, capturedDelta, capturedALog, capturedB, capturedC, capturedD);
                    DirectGpuTensorEngine.CopyResultInto(eng, result, output);
                },
                MambaSelectiveScanBackward<T>,
                savedState: null);
        }

        var output = new Tensor<T>(new[] { batch, seqLen, innerDim });

        if (typeof(T) == typeof(double))
        {
            MambaScanForwardDouble(
                (double[])(object)x.GetDataArray()!, (double[])(object)delta.GetDataArray()!,
                (double[])(object)aLog.GetDataArray()!, (double[])(object)bParam.GetDataArray()!,
                (double[])(object)cParam.GetDataArray()!, (double[])(object)dParam.GetDataArray()!,
                (double[])(object)output.GetDataArray()!, batch, seqLen, innerDim, stateDim);
        }
        else
        {
            MambaScanForwardGeneric<T>(
                x.GetDataArray()!, delta.GetDataArray()!, aLog.GetDataArray()!, bParam.GetDataArray()!,
                cParam.GetDataArray()!, dParam.GetDataArray()!, output.GetDataArray()!,
                batch, seqLen, innerDim, stateDim);
        }

        if (DifferentiableOps.IsRecording<T>())
        {
            DifferentiableOps.RecordIfActive<T>(
                "MambaSelectiveScan", output,
                new[] { x, delta, aLog, bParam, cParam, dParam },
                MambaSelectiveScanBackward<T>,
                savedState: null);
        }

        return output;
    }

    // ── Double fast path ─────────────────────────────────────────────────────────────────
    [MethodImpl(Hot)]
    private static void MambaScanForwardDouble(
        double[] X, double[] delta, double[] aLog, double[] B, double[] C, double[] D, double[] outp,
        int batch, int seqLen, int innerDim, int stateDim)
    {
        var pool = ArrayPool<double>.Shared;
        int isd = innerDim * stateDim;
        var negA = pool.Rent(isd);
        try
        {
        for (int i = 0; i < isd; i++) negA[i] = -Math.Exp(aLog[i]);

        // The recurrence is sequential over t, but every di (inner channel) evolves an independent
        // state row h[di,:], so di is an embarrassingly-parallel axis. Parallelize over di within each
        // batch element; each di owns a private state row and writes disjoint output slots (no locks).
        for (int b = 0; b < batch; b++)
        {
            int bb = b;
            CpuParallelSettings.ParallelForChunks(innerDim, MambaDiGrain, [MethodImpl(Hot)] (diStart, diCount) =>
            {
                var hRow = pool.Rent(stateDim);
                try
                {
                int diEnd = diStart + diCount;
                for (int di = diStart; di < diEnd; di++)
                {
                    Array.Clear(hRow, 0, stateDim);
                    int hrow = di * stateDim;
                    for (int t = 0; t < seqLen; t++)
                    {
                        int baseID = (bb * seqLen + t) * innerDim;
                        int baseSD = (bb * seqLen + t) * stateDim;
                        double dt = delta[baseID + di];
                        double xv = X[baseID + di];
                        double y = 0.0;
                        for (int ni = 0; ni < stateDim; ni++)
                        {
                            double aBar = Math.Exp(dt * negA[hrow + ni]);
                            double hv = aBar * hRow[ni] + dt * B[baseSD + ni] * xv;
                            hRow[ni] = hv;
                            y += C[baseSD + ni] * hv;
                        }
                        outp[baseID + di] = y + D[di] * xv;
                    }
                }
                }
                finally
                {
                    pool.Return(hRow);
                }
            });
        }
        }
        finally
        {
            pool.Return(negA);
        }
    }

    /// <summary>
    /// Minimum inner-channels (di) per parallel chunk for the Mamba selective-scan kernels. Below this
    /// the scan runs serially; above it the di axis is split across cores (each di owns a disjoint state
    /// row and output region, with an ordered reduction for the shared dB/dC gradients).
    /// </summary>
    private const int MambaDiGrain = 4;
    private const int MambaMaxBackwardGroups = 64;

    // dB and dC sum across channels. A lock prevents lost updates but leaves the order of
    // floating-point additions up to the scheduler. Partition channels independently of
    // worker count and merge their partials in order after each parallel wave. Reuse one
    // pair of pooled buffers per active slot across all waves and all batch rows.
    private static void MambaBackwardChunks<T>(int batch, int innerDim, int cells,
        Action<int, int, int, T[], T[]> accumulate, Action<int, T[], T[]> merge)
    {
        if (batch <= 0 || innerDim <= 0) return;
        // A fixed maximum number of logical groups bound the partial-reduction work for wide layers.
        // A small machine processes them in waves so scratch space scales with its workers.
        int width = Math.Max(MambaDiGrain, 1 + (innerDim - 1) / MambaMaxBackwardGroups);
        int groups = 1 + (innerDim - 1) / width;
        int slots = CpuParallelSettings.IsInParallelRegion ? 1 :
            Math.Min(groups, Math.Max(1, CpuParallelSettings.MaxDegreeOfParallelism));
        var pool = ArrayPool<T>.Shared;
        var partialB = new T[slots][];
        var partialC = new T[slots][];
        try
        {
            for (int i = 0; i < slots; i++)
            {
                partialB[i] = pool.Rent(cells);
                partialC[i] = pool.Rent(cells);
            }

            for (int b = 0; b < batch; b++)
            {
                int row = b;
                for (int first = 0; first < groups; first += slots)
                {
                    int wave = first;
                    int count = Math.Min(slots, groups - wave);
                    CpuParallelSettings.ParallelForChunks(count, 1, (start, length) =>
                    {
                        for (int i = start; i < start + length; i++)
                        {
                            int channel = (wave + i) * width;
                            accumulate(row, channel, Math.Min(width, innerDim - channel), partialB[i], partialC[i]);
                        }
                    });
                    for (int i = 0; i < count; i++)
                        merge(row * cells, partialB[i], partialC[i]);
                }
            }
        }
        finally
        {
            bool clear = PooledArrayReferences<T>.ContainsReferences;
            for (int i = 0; i < slots; i++)
            {
                if (partialB[i] is { } b) pool.Return(b, clear);
                if (partialC[i] is { } c) pool.Return(c, clear);
            }
        }
    }

    [MethodImpl(Hot)]
    private static void MambaScanBackwardDouble(
        double[] dOut, double[] X, double[] delta, double[] aLog, double[] B, double[] C, double[] D,
        double[] dX, double[] dDelta, double[] dALog, double[] dB, double[] dC, double[] dD,
        int batch, int seqLen, int innerDim, int stateDim)
    {
        var pool = ArrayPool<double>.Shared;
        int isd = innerDim * stateDim;
        var negA = pool.Rent(isd);
        try
        {
        for (int i = 0; i < isd; i++) negA[i] = -Math.Exp(aLog[i]);

        int sd = seqLen * stateDim;
        MambaBackwardChunks<double>(batch, innerDim, sd,
            [MethodImpl(Hot)] (bb, diStart, diCount, dBpart, dCpart) =>
            {
                var hTrajRow = pool.Rent(sd); // this di's state trajectory over time
                var st = pool.Rent(stateDim);
                var dhRow = pool.Rent(stateDim);
                try
                {
                Array.Clear(dBpart, 0, sd);
                Array.Clear(dCpart, 0, sd);
                int diEnd = diStart + diCount;
                for (int di = diStart; di < diEnd; di++)
                {
                    int hrow = di * stateDim;

                    // Forward recompute for this di-row, saving the post-update state trajectory.
                    Array.Clear(st, 0, stateDim);
                    for (int t = 0; t < seqLen; t++)
                    {
                        int baseID = (bb * seqLen + t) * innerDim;
                        int baseSD = (bb * seqLen + t) * stateDim;
                        double dt = delta[baseID + di];
                        double xv = X[baseID + di];
                        int rowOff = t * stateDim;
                        for (int ni = 0; ni < stateDim; ni++)
                        {
                            double aBar = Math.Exp(dt * negA[hrow + ni]);
                            st[ni] = aBar * st[ni] + dt * B[baseSD + ni] * xv;
                            hTrajRow[rowOff + ni] = st[ni];
                        }
                    }

                    // Reverse sweep (dhRow carries the adjoint state from t+1).
                    Array.Clear(dhRow, 0, stateDim);
                    for (int t = seqLen - 1; t >= 0; t--)
                    {
                        int baseID = (bb * seqLen + t) * innerDim;
                        int baseSD = (bb * seqLen + t) * stateDim;
                        int rowOff = t * stateDim;
                        int prevOff = (t - 1) * stateDim;
                        double dt = delta[baseID + di];
                        double xv = X[baseID + di];
                        double dOutVal = dOut[baseID + di];

                        // D skip connection.
                        dX[baseID + di] += D[di] * dOutVal;
                        dD[di] += xv * dOutVal;

                        double dDeltaAcc = 0.0;
                        for (int ni = 0; ni < stateDim; ni++)
                        {
                            double a = negA[hrow + ni];
                            double dtA = dt * a;
                            double aBar = Math.Exp(dtA);
                            double hCur = hTrajRow[rowOff + ni];
                            double hPrev = t > 0 ? hTrajRow[prevOff + ni] : 0.0;
                            double cVal = C[baseSD + ni];
                            double bVal = B[baseSD + ni];

                            // Output gradient into the state adjoint; dC from readout.
                            dhRow[ni] += cVal * dOutVal;
                            double dhVal = dhRow[ni];
                            dCpart[rowOff + ni] += hCur * dOutVal;

                            // d(Abar) = dh * h_prev  ; chain to delta (via Abar*A) and aLog (via Abar*dt*A).
                            double dAbar = dhVal * hPrev;
                            dDeltaAcc += dAbar * aBar * a;          // A_bar path: dAbar*Abar*A
                            dDeltaAcc += dhVal * bVal * xv;         // B*x path: dh*B*x
                            dBpart[rowOff + ni] += dhVal * dt * xv; // dB = dh*delta*x
                            dX[baseID + di] += dhVal * dt * bVal;   // dx (state path) = dh*delta*B
                            dALog[hrow + ni] += dAbar * aBar * dtA; // aLog: dAbar*Abar*(delta*A)

                            // Propagate adjoint to previous step: dh_{t-1} = Abar * dh_t.
                            dhRow[ni] = aBar * dhVal;
                        }
                        dDelta[baseID + di] = dDeltaAcc;
                    }
                }

                }
                finally
                {
                    pool.Return(hTrajRow);
                    pool.Return(st);
                    pool.Return(dhRow);
                }
            },
            (offset, dBpart, dCpart) =>
            {
                for (int i = 0; i < sd; i++)
                {
                    dB[offset + i] += dBpart[i];
                    dC[offset + i] += dCpart[i];
                }
            });
        }
        finally
        {
            pool.Return(negA);
        }
    }

    // ── Generic-T path ───────────────────────────────────────────────────────────────────
    private static void MambaScanForwardGeneric<T>(
        T[] X, T[] delta, T[] aLog, T[] B, T[] C, T[] D, T[] outp,
        int batch, int seqLen, int innerDim, int stateDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var pool = ArrayPool<T>.Shared;
        bool clear = AiDotNet.Tensors.Helpers.PooledArrayReferences<T>.ContainsReferences;
        int isd = innerDim * stateDim;
        var negA = pool.Rent(isd);
        try
        {
        for (int i = 0; i < isd; i++) negA[i] = ops.Negate(ops.Exp(aLog[i]));

        // Parallelize over di (each inner channel evolves an independent state row); see the double path.
        for (int b = 0; b < batch; b++)
        {
            int bb = b;
            CpuParallelSettings.ParallelForChunks(innerDim, MambaDiGrain, (diStart, diCount) =>
            {
                var hRow = pool.Rent(stateDim);
                try
                {
                int diEnd = diStart + diCount;
                for (int di = diStart; di < diEnd; di++)
                {
                    for (int i = 0; i < stateDim; i++) hRow[i] = ops.Zero;
                    int hrow = di * stateDim;
                    for (int t = 0; t < seqLen; t++)
                    {
                        int baseID = (bb * seqLen + t) * innerDim;
                        int baseSD = (bb * seqLen + t) * stateDim;
                        T dt = delta[baseID + di];
                        T xv = X[baseID + di];
                        T y = ops.Zero;
                        for (int ni = 0; ni < stateDim; ni++)
                        {
                            T aBar = ops.Exp(ops.Multiply(dt, negA[hrow + ni]));
                            T hv = ops.Add(ops.Multiply(aBar, hRow[ni]),
                                ops.Multiply(ops.Multiply(dt, B[baseSD + ni]), xv));
                            hRow[ni] = hv;
                            y = ops.Add(y, ops.Multiply(C[baseSD + ni], hv));
                        }
                        outp[baseID + di] = ops.Add(y, ops.Multiply(D[di], xv));
                    }
                }
                }
                finally
                {
                    pool.Return(hRow, clear);
                }
            });
        }
        }
        finally
        {
            pool.Return(negA, clear);
        }
    }

    private static void MambaScanBackwardGeneric<T>(
        T[] dOut, T[] X, T[] delta, T[] aLog, T[] B, T[] C, T[] D,
        T[] dX, T[] dDelta, T[] dALog, T[] dB, T[] dC, T[] dD,
        int batch, int seqLen, int innerDim, int stateDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var pool = ArrayPool<T>.Shared;
        bool clear = AiDotNet.Tensors.Helpers.PooledArrayReferences<T>.ContainsReferences;
        int isd = innerDim * stateDim;
        var negA = pool.Rent(isd);
        try
        {
        for (int i = 0; i < isd; i++) negA[i] = ops.Negate(ops.Exp(aLog[i]));

        int sd = seqLen * stateDim;
        MambaBackwardChunks<T>(batch, innerDim, sd,
            (bb, diStart, diCount, dBpart, dCpart) =>
            {
                var hTrajRow = pool.Rent(sd);
                var st = pool.Rent(stateDim);
                var dhRow = pool.Rent(stateDim);
                try
                {
                for (int i = 0; i < sd; i++) { dBpart[i] = ops.Zero; dCpart[i] = ops.Zero; }
                int diEnd = diStart + diCount;
                for (int di = diStart; di < diEnd; di++)
                {
                    int hrow = di * stateDim;

                    for (int i = 0; i < stateDim; i++) st[i] = ops.Zero;
                    for (int t = 0; t < seqLen; t++)
                    {
                        int baseID = (bb * seqLen + t) * innerDim;
                        int baseSD = (bb * seqLen + t) * stateDim;
                        T dt = delta[baseID + di];
                        T xv = X[baseID + di];
                        int rowOff = t * stateDim;
                        for (int ni = 0; ni < stateDim; ni++)
                        {
                            T aBar = ops.Exp(ops.Multiply(dt, negA[hrow + ni]));
                            st[ni] = ops.Add(ops.Multiply(aBar, st[ni]),
                                ops.Multiply(ops.Multiply(dt, B[baseSD + ni]), xv));
                            hTrajRow[rowOff + ni] = st[ni];
                        }
                    }

                    for (int i = 0; i < stateDim; i++) dhRow[i] = ops.Zero;
                    for (int t = seqLen - 1; t >= 0; t--)
                    {
                        int baseID = (bb * seqLen + t) * innerDim;
                        int baseSD = (bb * seqLen + t) * stateDim;
                        int rowOff = t * stateDim;
                        int prevOff = (t - 1) * stateDim;
                        T dt = delta[baseID + di];
                        T xv = X[baseID + di];
                        T dOutVal = dOut[baseID + di];

                        dX[baseID + di] = ops.Add(dX[baseID + di], ops.Multiply(D[di], dOutVal));
                        dD[di] = ops.Add(dD[di], ops.Multiply(xv, dOutVal));

                        T dDeltaAcc = ops.Zero;
                        for (int ni = 0; ni < stateDim; ni++)
                        {
                            T a = negA[hrow + ni];
                            T dtA = ops.Multiply(dt, a);
                            T aBar = ops.Exp(dtA);
                            T hCur = hTrajRow[rowOff + ni];
                            T hPrev = t > 0 ? hTrajRow[prevOff + ni] : ops.Zero;
                            T cVal = C[baseSD + ni];
                            T bVal = B[baseSD + ni];

                            dhRow[ni] = ops.Add(dhRow[ni], ops.Multiply(cVal, dOutVal));
                            T dhVal = dhRow[ni];
                            dCpart[rowOff + ni] = ops.Add(dCpart[rowOff + ni], ops.Multiply(hCur, dOutVal));

                            T dAbar = ops.Multiply(dhVal, hPrev);
                            dDeltaAcc = ops.Add(dDeltaAcc, ops.Multiply(ops.Multiply(dAbar, aBar), a));
                            dDeltaAcc = ops.Add(dDeltaAcc, ops.Multiply(dhVal, ops.Multiply(bVal, xv)));
                            dBpart[rowOff + ni] = ops.Add(dBpart[rowOff + ni], ops.Multiply(dhVal, ops.Multiply(dt, xv)));
                            dX[baseID + di] = ops.Add(dX[baseID + di], ops.Multiply(dhVal, ops.Multiply(dt, bVal)));
                            dALog[hrow + ni] = ops.Add(dALog[hrow + ni], ops.Multiply(ops.Multiply(dAbar, aBar), dtA));

                            dhRow[ni] = ops.Multiply(aBar, dhVal);
                        }
                        dDelta[baseID + di] = dDeltaAcc;
                    }
                }

                }
                finally
                {
                    pool.Return(hTrajRow, clear);
                    pool.Return(st, clear);
                    pool.Return(dhRow, clear);
                }
            },
            (offset, dBpart, dCpart) =>
            {
                for (int i = 0; i < sd; i++)
                {
                    dB[offset + i] = ops.Add(dB[offset + i], dBpart[i]);
                    dC[offset + i] = ops.Add(dC[offset + i], dCpart[i]);
                }
            });
        }
        finally
        {
            pool.Return(negA, clear);
        }
    }

    private static void MambaSelectiveScanBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var x = inputs[0];
        var delta = inputs[1];
        var aLog = inputs[2];
        var bParam = inputs[3];
        var cParam = inputs[4];
        var dParam = inputs[5];

        // Under create-graph the gradient must itself be differentiable: differentiate the scan written as recorded ops.
        if (BackwardFunctions<T>.CreatesGraph && MambaSelectiveScanBackwardCreateGraph<T>(gradOutput, inputs, engine, grads, x, delta, aLog, bParam, cParam, dParam))
            return;

        int batch = x.Shape[0];
        int seqLen = x.Shape[1];
        int innerDim = x.Shape[2];
        int stateDim = aLog.Shape[1];

        var dX = new Tensor<T>(new[] { batch, seqLen, innerDim });
        var dDelta = new Tensor<T>(new[] { batch, seqLen, innerDim });
        var dALog = new Tensor<T>(new[] { innerDim, stateDim });
        var dB = new Tensor<T>(new[] { batch, seqLen, stateDim });
        var dC = new Tensor<T>(new[] { batch, seqLen, stateDim });
        var dD = new Tensor<T>(ShapeOf(dParam));

        if (typeof(T) == typeof(double))
        {
            MambaScanBackwardDouble(
                (double[])(object)gradOutput.GetDataArray()!,
                (double[])(object)x.GetDataArray()!, (double[])(object)delta.GetDataArray()!,
                (double[])(object)aLog.GetDataArray()!, (double[])(object)bParam.GetDataArray()!,
                (double[])(object)cParam.GetDataArray()!, (double[])(object)dParam.GetDataArray()!,
                (double[])(object)dX.GetDataArray()!, (double[])(object)dDelta.GetDataArray()!,
                (double[])(object)dALog.GetDataArray()!, (double[])(object)dB.GetDataArray()!,
                (double[])(object)dC.GetDataArray()!, (double[])(object)dD.GetDataArray()!,
                batch, seqLen, innerDim, stateDim);
        }
        else
        {
            MambaScanBackwardGeneric<T>(
                gradOutput.GetDataArray()!,
                x.GetDataArray()!, delta.GetDataArray()!, aLog.GetDataArray()!,
                bParam.GetDataArray()!, cParam.GetDataArray()!, dParam.GetDataArray()!,
                dX.GetDataArray()!, dDelta.GetDataArray()!, dALog.GetDataArray()!,
                dB.GetDataArray()!, dC.GetDataArray()!, dD.GetDataArray()!,
                batch, seqLen, innerDim, stateDim);
        }

        if (DifferentiableOps.IsGradientRequired(x)) DifferentiableOps.AccumulateGrad(grads, x, dX, engine);
        if (DifferentiableOps.IsGradientRequired(delta)) DifferentiableOps.AccumulateGrad(grads, delta, dDelta, engine);
        if (DifferentiableOps.IsGradientRequired(aLog)) DifferentiableOps.AccumulateGrad(grads, aLog, dALog, engine);
        if (DifferentiableOps.IsGradientRequired(bParam)) DifferentiableOps.AccumulateGrad(grads, bParam, dB, engine);
        if (DifferentiableOps.IsGradientRequired(cParam)) DifferentiableOps.AccumulateGrad(grads, cParam, dC, engine);
        if (DifferentiableOps.IsGradientRequired(dParam)) DifferentiableOps.AccumulateGrad(grads, dParam, dD, engine);
    }

    // The create-graph path of MambaSelectiveScanBackward, kept out of it so its first-order path allocates no closure.
    private static bool MambaSelectiveScanBackwardCreateGraph<T>(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> x,
            Tensor<T> delta,
            Tensor<T> aLog,
            Tensor<T> bParam,
            Tensor<T> cParam,
            Tensor<T> dParam)
        => BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => MambaSelectiveScanComposite(e, x, delta, aLog, bParam, cParam, dParam));

    // The selective scan as recorded ops (the create-graph backward differentiates it):
    // h_t = exp(Δ_t ⊙ -exp(A)) ⊙ h_{t-1} + Δ_t ⊙ B_t ⊙ x_t,  y_t = Σ_n C_t ⊙ h_t + D ⊙ x_t.
    private static Tensor<T> MambaSelectiveScanComposite<T>(IEngine e, Tensor<T> x, Tensor<T> delta, Tensor<T> aLog,
        Tensor<T> bParam, Tensor<T> cParam, Tensor<T> dParam)
    {
        int batch = x.Shape[0], seqLen = x.Shape[1], innerDim = x.Shape[2], stateDim = aLog.Shape[1];
        var negA = RecordedOps<T>.R(e, e.TensorNegate(e.TensorExp(aLog)), 1, innerDim, stateDim);
        var d = RecordedOps<T>.R(e, dParam, 1, innerDim);
        Tensor<T> h = RecordedOps<T>.Zeros(batch, innerDim, stateDim);
        var ys = new List<Tensor<T>>(seqLen);
        for (int t = 0; t < seqLen; t++)
        {
            var xt = RecordedOps<T>.At(e, x, 1, t);
            var dt = RecordedOps<T>.R(e, RecordedOps<T>.At(e, delta, 1, t), batch, innerDim, 1);
            var bt = RecordedOps<T>.R(e, RecordedOps<T>.At(e, bParam, 1, t), batch, 1, stateDim);
            var ct = RecordedOps<T>.R(e, RecordedOps<T>.At(e, cParam, 1, t), batch, 1, stateDim);
            var aBar = e.TensorExp(RecordedOps<T>.Mul(e, dt, negA));
            var drive = RecordedOps<T>.Mul(e, RecordedOps<T>.Mul(e, dt, bt), RecordedOps<T>.R(e, xt, batch, innerDim, 1));
            h = RecordedOps<T>.Add(e, RecordedOps<T>.Mul(e, aBar, h), drive);
            var y = RecordedOps<T>.Sum(e, RecordedOps<T>.Mul(e, ct, h), 2, keep: false);
            ys.Add(RecordedOps<T>.Add(e, y, RecordedOps<T>.Mul(e, d, xt)));
        }
        return RecordedOps<T>.Stack(e, ys, 1);
    }
}
