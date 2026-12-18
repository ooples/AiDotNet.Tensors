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
    /// Fused Mamba-2 SSD (State Space Duality) scan over a whole sequence in a SINGLE op
    /// (forward + custom autodiff backward), replacing the per-element detached scalar loop the
    /// decomposed <c>Mamba2Block.SSDForward</c> ran — both slow AND detached from the autodiff tape
    /// (issue ooples/AiDotNet#1464). Per head (innerDim split into numHeads blocks of headDim) with
    /// PER-HEAD scalar A = -exp(aLog[h]) and per-head scalar delta, shared B/C across heads, and state
    /// h[di,n] = 0:
    /// <code>
    ///   Abar = exp(delta[h] * A[h])
    ///   h_t[di,n] = Abar * h_{t-1}[di,n] + delta[h] * B_t[n] * x_t[di]
    ///   y_t[di]   = sum_n C_t[n] * h_t[di,n] + D[h] * x_t[di]
    /// </code>
    /// The chunked SSD algorithm in the paper is mathematically this recurrence; the fused op computes
    /// it sequentially with one differentiable tape node (BPTT adjoint), safe under a GradientTape.
    /// </summary>
    /// <param name="x">Post-conv/SiLU input [batch, seqLen, innerDim].</param>
    /// <param name="delta">Per-head timestep [batch, seqLen, numHeads] (post-softplus).</param>
    /// <param name="aLog">Per-head log decay [numHeads]; A = -exp(aLog).</param>
    /// <param name="bParam">Shared B [batch, seqLen, stateDim].</param>
    /// <param name="cParam">Shared C [batch, seqLen, stateDim].</param>
    /// <param name="dParam">Per-head skip D [numHeads].</param>
    /// <param name="numHeads">Number of heads; innerDim must be divisible by it.</param>
    /// <returns>The SSD output [batch, seqLen, innerDim].</returns>
    public virtual Tensor<T> Mamba2SsdScanForward<T>(
        Tensor<T> x, Tensor<T> delta, Tensor<T> aLog, Tensor<T> bParam, Tensor<T> cParam, Tensor<T> dParam, int numHeads)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (delta is null) throw new ArgumentNullException(nameof(delta));
        if (aLog is null) throw new ArgumentNullException(nameof(aLog));
        if (bParam is null) throw new ArgumentNullException(nameof(bParam));
        if (cParam is null) throw new ArgumentNullException(nameof(cParam));
        if (dParam is null) throw new ArgumentNullException(nameof(dParam));
        if (numHeads < 1) throw new ArgumentOutOfRangeException(nameof(numHeads));
        if (x.Rank != 3)
            throw new ArgumentException($"Mamba2SsdScanForward expects rank-3 x [batch, seqLen, innerDim]; got rank {x.Rank}.", nameof(x));

        int batch = x.Shape[0];
        int seqLen = x.Shape[1];
        int innerDim = x.Shape[2];
        if (innerDim % numHeads != 0)
            throw new ArgumentException($"innerDim ({innerDim}) must be divisible by numHeads ({numHeads}).", nameof(numHeads));
        int headDim = innerDim / numHeads;
        // Validate bParam is fully rank-3 [batch, seqLen, stateDim] BEFORE reading
        // Shape[2] — otherwise a rank/batch/seq mismatch would misindex or throw a
        // late IndexOutOfRangeException instead of a clear argument error.
        if (bParam.Rank != 3 || bParam.Shape[0] != batch || bParam.Shape[1] != seqLen)
            throw new ArgumentException($"bParam must be [batch={batch}, seqLen={seqLen}, stateDim].", nameof(bParam));
        int stateDim = bParam.Shape[2];
        if (delta.Rank != 3 || delta.Shape[0] != batch || delta.Shape[1] != seqLen || delta.Shape[2] != numHeads)
            throw new ArgumentException($"delta must be [batch={batch}, seqLen={seqLen}, numHeads={numHeads}].", nameof(delta));
        if (aLog.Length != numHeads)
            throw new ArgumentException($"aLog length ({aLog.Length}) must equal numHeads ({numHeads}).", nameof(aLog));
        if (cParam.Rank != 3 || cParam.Shape[0] != batch || cParam.Shape[1] != seqLen || cParam.Shape[2] != stateDim)
            throw new ArgumentException($"cParam must be [batch={batch}, seqLen={seqLen}, stateDim={stateDim}].", nameof(cParam));
        if (dParam.Length != numHeads)
            throw new ArgumentException($"dParam length ({dParam.Length}) must equal numHeads ({numHeads}).", nameof(dParam));

        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
        {
            var capturedX = x;
            var capturedDelta = delta;
            var capturedALog = aLog;
            var capturedB = bParam;
            var capturedC = cParam;
            var capturedD = dParam;
            int capturedNumHeads = numHeads;
            return scope.RecordVariadic(
                LazyNodeType.Custom,
                "Mamba2SsdScan",
                new[] { x, delta, aLog, bParam, cParam, dParam },
                new[] { batch, seqLen, innerDim },
                (eng, output) =>
                {
                    var result = eng.Mamba2SsdScanForward(
                        capturedX, capturedDelta, capturedALog, capturedB, capturedC, capturedD,
                        capturedNumHeads);
                    DirectGpuTensorEngine.CopyResultInto(eng, result, output);
                },
                Mamba2SsdScanBackward<T>,
                new object[] { numHeads });
        }

        var output = new Tensor<T>(new[] { batch, seqLen, innerDim });

        if (typeof(T) == typeof(double))
        {
            Mamba2ForwardDouble(
                (double[])(object)x.GetDataArray()!, (double[])(object)delta.GetDataArray()!,
                (double[])(object)aLog.GetDataArray()!, (double[])(object)bParam.GetDataArray()!,
                (double[])(object)cParam.GetDataArray()!, (double[])(object)dParam.GetDataArray()!,
                (double[])(object)output.GetDataArray()!, batch, seqLen, innerDim, numHeads, headDim, stateDim);
        }
        else
        {
            Mamba2ForwardGeneric<T>(
                x.GetDataArray()!, delta.GetDataArray()!, aLog.GetDataArray()!, bParam.GetDataArray()!,
                cParam.GetDataArray()!, dParam.GetDataArray()!, output.GetDataArray()!,
                batch, seqLen, innerDim, numHeads, headDim, stateDim);
        }

        if (DifferentiableOps.IsRecording<T>())
        {
            DifferentiableOps.RecordIfActive<T>(
                "Mamba2SsdScan", output,
                new[] { x, delta, aLog, bParam, cParam, dParam },
                Mamba2SsdScanBackward<T>,
                savedState: new object[] { numHeads });
        }

        return output;
    }

    // ── Double fast path ─────────────────────────────────────────────────────────────────
    [MethodImpl(Hot)]
    private static void Mamba2ForwardDouble(
        double[] X, double[] delta, double[] aLog, double[] B, double[] C, double[] D, double[] outp,
        int batch, int seqLen, int innerDim, int numHeads, int headDim, int sd)
    {
        var pool = ArrayPool<double>.Shared;
        var negA = pool.Rent(numHeads);
        try
        {
            for (int hi = 0; hi < numHeads; hi++) negA[hi] = -Math.Exp(aLog[hi]);
            int hd = headDim * sd;
            // Each head hi owns a disjoint state block and output region (B/C are shared but only read here),
            // so the head axis is parallelizable with no reduction in the forward. Keep b outer; head-local
            // state. (di within a head share the head's scalar dt/aBar but distinct state rows.)
            for (int b = 0; b < batch; b++)
            {
                int bIdx = b;
                CpuParallelSettings.ParallelForChunks(numHeads, MambaDiGrain, [MethodImpl(Hot)] (hStart, hCount) =>
                {
                    var hHead = pool.Rent(hd);
                    try
                    {
                        int hEnd = hStart + hCount;
                        for (int hi = hStart; hi < hEnd; hi++)
                        {
                            Array.Clear(hHead, 0, hd);
                            double aHi = negA[hi];
                            double dv = D[hi];
                            int dimStart = hi * headDim;
                            for (int t = 0; t < seqLen; t++)
                            {
                                int btInner = (bIdx * seqLen + t) * innerDim;
                                int btState = (bIdx * seqLen + t) * sd;
                                int btHead = (bIdx * seqLen + t) * numHeads;
                                double dt = delta[btHead + hi];
                                double aBar = Math.Exp(dt * aHi);
                                for (int di = 0; di < headDim; di++)
                                {
                                    int flatD = dimStart + di;
                                    double xv = X[btInner + flatD];
                                    int hsBase = di * sd; // head-local state row
                                    double y = 0.0;
                                    for (int n = 0; n < sd; n++)
                                    {
                                        double hNew = aBar * hHead[hsBase + n] + dt * B[btState + n] * xv;
                                        hHead[hsBase + n] = hNew;
                                        y += C[btState + n] * hNew;
                                    }
                                    outp[btInner + flatD] = y + dv * xv;
                                }
                            }
                        }
                    }
                    finally
                    {
                        pool.Return(hHead);
                    }
                });
            }
        }
        finally
        {
            pool.Return(negA);
        }
    }

    [MethodImpl(Hot)]
    private static void Mamba2BackwardDouble(
        double[] dOut, double[] X, double[] delta, double[] aLog, double[] B, double[] C, double[] D,
        double[] dX, double[] dDelta, double[] dALog, double[] dB, double[] dC, double[] dD,
        int batch, int seqLen, int innerDim, int numHeads, int headDim, int sd)
    {
        var pool = ArrayPool<double>.Shared;
        var negA = pool.Rent(numHeads);
        int hd = headDim * sd; // head-local state size
        int seqSd = seqLen * sd;
        int trajLen = seqLen * hd;
        try
        {
        for (int hi = 0; hi < numHeads; hi++) negA[hi] = -Math.Exp(aLog[hi]);

        // Parallelize over the head axis hi. dDelta/dALog/dD are per-head and dX per-flatD (all owned by
        // hi), so they're written lock-free; B/C are shared across heads, so dB/dC (summed over heads) use
        // per-chunk private partials reduced under a coarse lock. Keep b outer; head-local state/trajectory.
        var reduceLock = new object();
        for (int b = 0; b < batch; b++)
        {
            int bIdx = b;
            CpuParallelSettings.ParallelForChunks(numHeads, MambaDiGrain, [MethodImpl(Hot)] (hStart, hCount) =>
            {
                var hHead = pool.Rent(hd);
                var hTrajHead = pool.Rent(trajLen);
                var dhHead = pool.Rent(hd);
                var dBpart = pool.Rent(seqSd);
                var dCpart = pool.Rent(seqSd);
                try
                {
                Array.Clear(dBpart, 0, seqSd);
                Array.Clear(dCpart, 0, seqSd);
                int hEnd = hStart + hCount;
                for (int hi = hStart; hi < hEnd; hi++)
                {
                    double aHi = negA[hi];
                    int dimStart = hi * headDim;

                    // Forward recompute for this head, saving its post-update state trajectory.
                    Array.Clear(hHead, 0, hd);
                    for (int t = 0; t < seqLen; t++)
                    {
                        int btInner = (bIdx * seqLen + t) * innerDim;
                        int btState = (bIdx * seqLen + t) * sd;
                        int btHead = (bIdx * seqLen + t) * numHeads;
                        double dt = delta[btHead + hi];
                        double aBar = Math.Exp(dt * aHi);
                        for (int di = 0; di < headDim; di++)
                        {
                            int flatD = dimStart + di;
                            double xv = X[btInner + flatD];
                            int hsBase = di * sd;
                            for (int n = 0; n < sd; n++)
                                hHead[hsBase + n] = aBar * hHead[hsBase + n] + dt * B[btState + n] * xv;
                        }
                        Array.Copy(hHead, 0, hTrajHead, t * hd, hd);
                    }

                    // Reverse sweep.
                    Array.Clear(dhHead, 0, hd);
                    for (int t = seqLen - 1; t >= 0; t--)
                    {
                        int btInner = (bIdx * seqLen + t) * innerDim;
                        int btState = (bIdx * seqLen + t) * sd;
                        int btHead = (bIdx * seqLen + t) * numHeads;
                        int stOff = t * hd, spOff = (t - 1) * hd, dbOff = t * sd;
                        double dt = delta[btHead + hi];
                        double a = aHi;
                        double aBar = Math.Exp(dt * a);
                        double dDeltaAcc = 0.0, dALogAcc = 0.0, dDAcc = 0.0;
                        for (int di = 0; di < headDim; di++)
                        {
                            int flatD = dimStart + di;
                            double xv = X[btInner + flatD];
                            int hsBase = di * sd;
                            double dOutVal = dOut[btInner + flatD];

                            // D skip: y += D[h]*x.
                            dX[btInner + flatD] += D[hi] * dOutVal;
                            dDAcc += xv * dOutVal;

                            for (int n = 0; n < sd; n++)
                            {
                                double hCur = hTrajHead[stOff + hsBase + n];
                                double hPrev = t > 0 ? hTrajHead[spOff + hsBase + n] : 0.0;
                                // Output: dh += C*dOut ; dC += h_t*dOut (private partial).
                                dhHead[hsBase + n] += C[btState + n] * dOutVal;
                                dCpart[dbOff + n] += hCur * dOutVal;
                                double dhVal = dhHead[hsBase + n];

                                // h_t = aBar*hPrev + dt*B*x.
                                double dAbar = dhVal * hPrev;
                                dDeltaAcc += dAbar * aBar * a;            // A-path: dAbar*Abar*A
                                dALogAcc += dAbar * aBar * (dt * a);      // aLog: dAbar*Abar*(dt*A)
                                dDeltaAcc += dhVal * B[btState + n] * xv; // B*x path
                                dBpart[dbOff + n] += dhVal * dt * xv;
                                dX[btInner + flatD] += dhVal * dt * B[btState + n];

                                // Propagate to previous step.
                                dhHead[hsBase + n] = dhVal * aBar;
                            }
                        }
                        dDelta[btHead + hi] += dDeltaAcc;
                        dALog[hi] += dALogAcc;
                        dD[hi] += dDAcc;
                    }
                }

                // Reduce this chunk's dB/dC partials into the shared gradients (cross-head sum).
                lock (reduceLock)
                {
                    for (int t = 0; t < seqLen; t++)
                    {
                        int btState = (bIdx * seqLen + t) * sd;
                        int dbOff = t * sd;
                        for (int n = 0; n < sd; n++)
                        {
                            dB[btState + n] += dBpart[dbOff + n];
                            dC[btState + n] += dCpart[dbOff + n];
                        }
                    }
                }
                }
                finally
                {
                    pool.Return(hHead);
                    pool.Return(hTrajHead);
                    pool.Return(dhHead);
                    pool.Return(dBpart);
                    pool.Return(dCpart);
                }
            });
        }
        }
        finally
        {
            pool.Return(negA);
        }
    }

    // ── Generic-T path ───────────────────────────────────────────────────────────────────
    private static void Mamba2ForwardGeneric<T>(
        T[] X, T[] delta, T[] aLog, T[] B, T[] C, T[] D, T[] outp,
        int batch, int seqLen, int innerDim, int numHeads, int headDim, int sd)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var pool = ArrayPool<T>.Shared;
#if NETCOREAPP2_1_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        bool clear = RuntimeHelpers.IsReferenceOrContainsReferences<T>();
#else
        bool clear = !typeof(T).IsValueType;
#endif
        var negA = pool.Rent(numHeads);
        int hd = headDim * sd;
        try
        {
        for (int hi = 0; hi < numHeads; hi++) negA[hi] = ops.Negate(ops.Exp(aLog[hi]));
        // Head-parallel with b outer; head-local state. See Mamba2ForwardDouble.
        for (int b = 0; b < batch; b++)
        {
            int bIdx = b;
            CpuParallelSettings.ParallelForChunks(numHeads, MambaDiGrain, (hStart, hCount) =>
            {
                var hHead = pool.Rent(hd);
                try
                {
                int hEnd = hStart + hCount;
                for (int hi = hStart; hi < hEnd; hi++)
                {
                    for (int i = 0; i < hd; i++) hHead[i] = ops.Zero;
                    T aHi = negA[hi];
                    T dv = D[hi];
                    int dimStart = hi * headDim;
                    for (int t = 0; t < seqLen; t++)
                    {
                        int btInner = (bIdx * seqLen + t) * innerDim;
                        int btState = (bIdx * seqLen + t) * sd;
                        int btHead = (bIdx * seqLen + t) * numHeads;
                        T dt = delta[btHead + hi];
                        T aBar = ops.Exp(ops.Multiply(dt, aHi));
                        for (int di = 0; di < headDim; di++)
                        {
                            int flatD = dimStart + di;
                            T xv = X[btInner + flatD];
                            int hsBase = di * sd;
                            T y = ops.Zero;
                            for (int n = 0; n < sd; n++)
                            {
                                T hNew = ops.Add(ops.Multiply(aBar, hHead[hsBase + n]),
                                    ops.Multiply(dt, ops.Multiply(B[btState + n], xv)));
                                hHead[hsBase + n] = hNew;
                                y = ops.Add(y, ops.Multiply(C[btState + n], hNew));
                            }
                            outp[btInner + flatD] = ops.Add(y, ops.Multiply(dv, xv));
                        }
                    }
                }
                }
                finally
                {
                    pool.Return(hHead, clear);
                }
            });
        }
        }
        finally
        {
            pool.Return(negA, clear);
        }
    }

    private static void Mamba2BackwardGeneric<T>(
        T[] dOut, T[] X, T[] delta, T[] aLog, T[] B, T[] C, T[] D,
        T[] dX, T[] dDelta, T[] dALog, T[] dB, T[] dC, T[] dD,
        int batch, int seqLen, int innerDim, int numHeads, int headDim, int sd)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var pool = ArrayPool<T>.Shared;
#if NETCOREAPP2_1_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        bool clear = RuntimeHelpers.IsReferenceOrContainsReferences<T>();
#else
        bool clear = !typeof(T).IsValueType;
#endif
        var negA = pool.Rent(numHeads);
        int hd = headDim * sd;
        int seqSd = seqLen * sd;
        int trajLen = seqLen * hd;
        try
        {
        for (int hi = 0; hi < numHeads; hi++) negA[hi] = ops.Negate(ops.Exp(aLog[hi]));

        // Head-parallel with b outer; head-local state/trajectory; per-chunk dB/dC partials (cross-head
        // reduction) under a coarse lock. See Mamba2BackwardDouble.
        var reduceLock = new object();
        for (int b = 0; b < batch; b++)
        {
            int bIdx = b;
            CpuParallelSettings.ParallelForChunks(numHeads, MambaDiGrain, (hStart, hCount) =>
            {
                var hHead = pool.Rent(hd);
                var hTrajHead = pool.Rent(trajLen);
                var dhHead = pool.Rent(hd);
                var dBpart = pool.Rent(seqSd);
                var dCpart = pool.Rent(seqSd);
                try
                {
                for (int i = 0; i < seqSd; i++) { dBpart[i] = ops.Zero; dCpart[i] = ops.Zero; }
                int hEnd = hStart + hCount;
                for (int hi = hStart; hi < hEnd; hi++)
                {
                    T aHi = negA[hi];
                    int dimStart = hi * headDim;

                    for (int i = 0; i < hd; i++) hHead[i] = ops.Zero;
                    for (int t = 0; t < seqLen; t++)
                    {
                        int btInner = (bIdx * seqLen + t) * innerDim;
                        int btState = (bIdx * seqLen + t) * sd;
                        int btHead = (bIdx * seqLen + t) * numHeads;
                        T dt = delta[btHead + hi];
                        T aBar = ops.Exp(ops.Multiply(dt, aHi));
                        for (int di = 0; di < headDim; di++)
                        {
                            int flatD = dimStart + di;
                            T xv = X[btInner + flatD];
                            int hsBase = di * sd;
                            for (int n = 0; n < sd; n++)
                                hHead[hsBase + n] = ops.Add(ops.Multiply(aBar, hHead[hsBase + n]),
                                    ops.Multiply(dt, ops.Multiply(B[btState + n], xv)));
                        }
                        Array.Copy(hHead, 0, hTrajHead, t * hd, hd);
                    }

                    for (int i = 0; i < hd; i++) dhHead[i] = ops.Zero;
                    for (int t = seqLen - 1; t >= 0; t--)
                    {
                        int btInner = (bIdx * seqLen + t) * innerDim;
                        int btState = (bIdx * seqLen + t) * sd;
                        int btHead = (bIdx * seqLen + t) * numHeads;
                        int stOff = t * hd, spOff = (t - 1) * hd, dbOff = t * sd;
                        T dt = delta[btHead + hi];
                        T a = aHi;
                        T aBar = ops.Exp(ops.Multiply(dt, a));
                        T dDeltaAcc = ops.Zero, dALogAcc = ops.Zero, dDAcc = ops.Zero;
                        for (int di = 0; di < headDim; di++)
                        {
                            int flatD = dimStart + di;
                            T xv = X[btInner + flatD];
                            int hsBase = di * sd;
                            T dOutVal = dOut[btInner + flatD];
                            dX[btInner + flatD] = ops.Add(dX[btInner + flatD], ops.Multiply(D[hi], dOutVal));
                            dDAcc = ops.Add(dDAcc, ops.Multiply(xv, dOutVal));
                            for (int n = 0; n < sd; n++)
                            {
                                T hCur = hTrajHead[stOff + hsBase + n];
                                T hPrev = t > 0 ? hTrajHead[spOff + hsBase + n] : ops.Zero;
                                dhHead[hsBase + n] = ops.Add(dhHead[hsBase + n], ops.Multiply(C[btState + n], dOutVal));
                                dCpart[dbOff + n] = ops.Add(dCpart[dbOff + n], ops.Multiply(hCur, dOutVal));
                                T dhVal = dhHead[hsBase + n];
                                T dAbar = ops.Multiply(dhVal, hPrev);
                                dDeltaAcc = ops.Add(dDeltaAcc, ops.Multiply(ops.Multiply(dAbar, aBar), a));
                                dALogAcc = ops.Add(dALogAcc, ops.Multiply(ops.Multiply(dAbar, aBar), ops.Multiply(dt, a)));
                                dDeltaAcc = ops.Add(dDeltaAcc, ops.Multiply(dhVal, ops.Multiply(B[btState + n], xv)));
                                dBpart[dbOff + n] = ops.Add(dBpart[dbOff + n], ops.Multiply(dhVal, ops.Multiply(dt, xv)));
                                dX[btInner + flatD] = ops.Add(dX[btInner + flatD], ops.Multiply(dhVal, ops.Multiply(dt, B[btState + n])));
                                dhHead[hsBase + n] = ops.Multiply(dhVal, aBar);
                            }
                        }
                        dDelta[btHead + hi] = ops.Add(dDelta[btHead + hi], dDeltaAcc);
                        dALog[hi] = ops.Add(dALog[hi], dALogAcc);
                        dD[hi] = ops.Add(dD[hi], dDAcc);
                    }
                }

                lock (reduceLock)
                {
                    for (int t = 0; t < seqLen; t++)
                    {
                        int btState = (bIdx * seqLen + t) * sd;
                        int dbOff = t * sd;
                        for (int n = 0; n < sd; n++)
                        {
                            dB[btState + n] = ops.Add(dB[btState + n], dBpart[dbOff + n]);
                            dC[btState + n] = ops.Add(dC[btState + n], dCpart[dbOff + n]);
                        }
                    }
                }
                }
                finally
                {
                    pool.Return(hHead, clear);
                    pool.Return(hTrajHead, clear);
                    pool.Return(dhHead, clear);
                    pool.Return(dBpart, clear);
                    pool.Return(dCpart, clear);
                }
            });
        }
        }
        finally
        {
            pool.Return(negA, clear);
        }
    }

    private static void Mamba2SsdScanBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int numHeads = (int)savedState[0];
        var x = inputs[0];
        var delta = inputs[1];
        var aLog = inputs[2];
        var bParam = inputs[3];
        var cParam = inputs[4];
        var dParam = inputs[5];

        // Under create-graph the gradient must itself be differentiable: differentiate the scan written as recorded ops.
        if (BackwardFunctions<T>.CreatesGraph && Mamba2SsdScanBackwardCreateGraph<T>(gradOutput, inputs, engine, grads, x, delta, aLog, bParam, cParam, dParam, numHeads))
            return;

        int batch = x.Shape[0];
        int seqLen = x.Shape[1];
        int innerDim = x.Shape[2];
        int headDim = innerDim / numHeads;
        int stateDim = bParam.Shape[2];

        var dX = new Tensor<T>(new[] { batch, seqLen, innerDim });
        var dDelta = new Tensor<T>(new[] { batch, seqLen, numHeads });
        var dALog = new Tensor<T>(ShapeOf(aLog));
        var dB = new Tensor<T>(new[] { batch, seqLen, stateDim });
        var dC = new Tensor<T>(new[] { batch, seqLen, stateDim });
        var dD = new Tensor<T>(ShapeOf(dParam));

        if (typeof(T) == typeof(double))
        {
            Mamba2BackwardDouble(
                (double[])(object)gradOutput.GetDataArray()!,
                (double[])(object)x.GetDataArray()!, (double[])(object)delta.GetDataArray()!,
                (double[])(object)aLog.GetDataArray()!, (double[])(object)bParam.GetDataArray()!,
                (double[])(object)cParam.GetDataArray()!, (double[])(object)dParam.GetDataArray()!,
                (double[])(object)dX.GetDataArray()!, (double[])(object)dDelta.GetDataArray()!,
                (double[])(object)dALog.GetDataArray()!, (double[])(object)dB.GetDataArray()!,
                (double[])(object)dC.GetDataArray()!, (double[])(object)dD.GetDataArray()!,
                batch, seqLen, innerDim, numHeads, headDim, stateDim);
        }
        else
        {
            Mamba2BackwardGeneric<T>(
                gradOutput.GetDataArray()!,
                x.GetDataArray()!, delta.GetDataArray()!, aLog.GetDataArray()!,
                bParam.GetDataArray()!, cParam.GetDataArray()!, dParam.GetDataArray()!,
                dX.GetDataArray()!, dDelta.GetDataArray()!, dALog.GetDataArray()!,
                dB.GetDataArray()!, dC.GetDataArray()!, dD.GetDataArray()!,
                batch, seqLen, innerDim, numHeads, headDim, stateDim);
        }

        if (DifferentiableOps.IsGradientRequired(x)) DifferentiableOps.AccumulateGrad(grads, x, dX, engine);
        if (DifferentiableOps.IsGradientRequired(delta)) DifferentiableOps.AccumulateGrad(grads, delta, dDelta, engine);
        if (DifferentiableOps.IsGradientRequired(aLog)) DifferentiableOps.AccumulateGrad(grads, aLog, dALog, engine);
        if (DifferentiableOps.IsGradientRequired(bParam)) DifferentiableOps.AccumulateGrad(grads, bParam, dB, engine);
        if (DifferentiableOps.IsGradientRequired(cParam)) DifferentiableOps.AccumulateGrad(grads, cParam, dC, engine);
        if (DifferentiableOps.IsGradientRequired(dParam)) DifferentiableOps.AccumulateGrad(grads, dParam, dD, engine);
    }

    // The create-graph path of Mamba2SsdScanBackward, kept out of it so its first-order path allocates no closure.
    private static bool Mamba2SsdScanBackwardCreateGraph<T>(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> x,
            Tensor<T> delta,
            Tensor<T> aLog,
            Tensor<T> bParam,
            Tensor<T> cParam,
            Tensor<T> dParam,
            int numHeads)
        => BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => Mamba2SsdComposite(e, x, delta, aLog, bParam, cParam, dParam, numHeads));

    // The SSD recurrence as recorded ops, per head h: h_t = exp(Δ_t[h]·-exp(aLog[h])) h_{t-1} + Δ_t[h] B_t x_t,
    // y_t = Σ_n C_t h_t + D[h] x_t.
    private static Tensor<T> Mamba2SsdComposite<T>(IEngine e, Tensor<T> x, Tensor<T> delta, Tensor<T> aLog,
        Tensor<T> bParam, Tensor<T> cParam, Tensor<T> dParam, int numHeads)
    {
        int batch = x.Shape[0], seqLen = x.Shape[1], innerDim = x.Shape[2], headDim = innerDim / numHeads;
        int stateDim = bParam.Shape[2];
        var negA = RecordedOps<T>.R(e, e.TensorNegate(e.TensorExp(RecordedOps<T>.R(e, aLog, numHeads))), 1, numHeads, 1, 1);
        var d = RecordedOps<T>.R(e, dParam, 1, numHeads, 1);
        Tensor<T> h = RecordedOps<T>.Zeros(batch, numHeads, headDim, stateDim);
        var ys = new List<Tensor<T>>(seqLen);
        for (int t = 0; t < seqLen; t++)
        {
            var dt = RecordedOps<T>.R(e, RecordedOps<T>.At(e, delta, 1, t), batch, numHeads, 1, 1);
            var xt = RecordedOps<T>.R(e, RecordedOps<T>.At(e, x, 1, t), batch, numHeads, headDim);
            var bt = RecordedOps<T>.R(e, RecordedOps<T>.At(e, bParam, 1, t), batch, 1, 1, stateDim);
            var ct = RecordedOps<T>.R(e, RecordedOps<T>.At(e, cParam, 1, t), batch, 1, 1, stateDim);
            var aBar = e.TensorExp(RecordedOps<T>.Mul(e, dt, negA));
            var drive = RecordedOps<T>.Mul(e, RecordedOps<T>.Mul(e, dt, bt), RecordedOps<T>.R(e, xt, batch, numHeads, headDim, 1));
            h = RecordedOps<T>.Add(e, RecordedOps<T>.Mul(e, aBar, h), drive);
            var y = RecordedOps<T>.Add(e, RecordedOps<T>.Sum(e, RecordedOps<T>.Mul(e, ct, h), 3, keep: false), RecordedOps<T>.Mul(e, d, xt));
            ys.Add(RecordedOps<T>.R(e, y, batch, innerDim));
        }
        return RecordedOps<T>.Stack(e, ys, 1);
    }
}
