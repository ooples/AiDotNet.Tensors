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
    private const double XLstmIGateClamp = 4.85e8; // exp(20) overflow guard on the exponential input gate.
    // The official mLSTM normalizer max(|n~ q|, exp(-m)) + eps on the stabilized states; on the unstabilized
    // states the scan carries, that is max(|n q|, 1) + eps * exp(m_t) with exp(m_t) = max(f_t exp(m_t-1), i_t).
    private const double XLstmNormalizerEpsilon = 1e-6;

    /// <summary>
    /// Fused xLSTM (mLSTM) matrix-memory recurrence over a whole sequence in a SINGLE op
    /// (forward + custom autodiff backward), replacing the per-element detached scalar loop the
    /// decomposed <c>ExtendedLSTMLayer</c> ran — both slow AND detached from the autodiff tape
    /// (issue ooples/AiDotNet#1464). Per head, key scale κ = 1/sqrt(headDim), scalar-per-head gates
    /// i (exp input), f (sigmoid forget), o (sigmoid output), matrix cell C and normalizer n at 0:
    /// <code>
    ///   kS[j] = κ * K_t[j]
    ///   n_t[di]    = f_t * n_{t-1}[di] + i_t * kS[di]
    ///   C_t[di,ki] = f_t * C_{t-1}[di,ki] + i_t * V_t[di] * kS[ki]
    ///   num[di]    = sum_ki C_t[di,ki] * Q_t[ki]
    ///   E_t        = max(f_t * E_{t-1}, i_t)          (E = exp(m), the official stabilizer; E_{-1} = 0)
    ///   nf         = max(|sum_j n_t[j] * Q_t[j]|, 1) + eps * E_t      (eps = 1e-6)
    ///   h_t[di]    = o_t * num[di] / nf
    /// </code>
    /// The gates are passed post-activation (i = exp(...), f/o = sigmoid(...)) as scalar-per-head
    /// values (and i is clamped to <see cref="XLstmIGateClamp"/>). Records one differentiable tape
    /// node (the BPTT adjoint), so it is safe under an active <c>GradientTape</c>.
    /// </summary>
    /// <param name="qProj">Query projection [batch, seqLen, modelDim].</param>
    /// <param name="kProj">Key projection [batch, seqLen, modelDim] (scaled by 1/sqrt(headDim) internally).</param>
    /// <param name="vProj">Value projection [batch, seqLen, modelDim].</param>
    /// <param name="iGate">Post-exp scalar-per-head input gate [batch, seqLen, numHeads].</param>
    /// <param name="fGate">Post-sigmoid scalar-per-head forget gate [batch, seqLen, numHeads].</param>
    /// <param name="oGate">Post-sigmoid scalar-per-head output gate [batch, seqLen, numHeads].</param>
    /// <param name="numHeads">Number of heads; modelDim must be divisible by it.</param>
    /// <returns>The pre-output-projection hidden state [batch, seqLen, modelDim].</returns>
    public virtual Tensor<T> XLstmScanForward<T>(
        Tensor<T> qProj, Tensor<T> kProj, Tensor<T> vProj,
        Tensor<T> iGate, Tensor<T> fGate, Tensor<T> oGate, int numHeads)
    {
        if (qProj is null) throw new ArgumentNullException(nameof(qProj));
        if (kProj is null) throw new ArgumentNullException(nameof(kProj));
        if (vProj is null) throw new ArgumentNullException(nameof(vProj));
        if (iGate is null) throw new ArgumentNullException(nameof(iGate));
        if (fGate is null) throw new ArgumentNullException(nameof(fGate));
        if (oGate is null) throw new ArgumentNullException(nameof(oGate));
        if (numHeads < 1) throw new ArgumentOutOfRangeException(nameof(numHeads));
        if (qProj.Rank != 3)
            throw new ArgumentException($"XLstmScanForward expects rank-3 inputs [batch, seqLen, modelDim]; got rank {qProj.Rank}.", nameof(qProj));

        int batch = qProj.Shape[0];
        int seqLen = qProj.Shape[1];
        int modelDim = qProj.Shape[2];
        if (modelDim % numHeads != 0)
            throw new ArgumentException($"modelDim ({modelDim}) must be divisible by numHeads ({numHeads}).", nameof(numHeads));
        int headDim = modelDim / numHeads;
        EnsureSameShape(qProj, kProj, nameof(kProj));
        EnsureSameShape(qProj, vProj, nameof(vProj));
        // Gates are scalar-per-head: [batch, seqLen, numHeads], not the full modelDim.
        EnsureGateShape(iGate, batch, seqLen, numHeads, nameof(iGate));
        EnsureGateShape(fGate, batch, seqLen, numHeads, nameof(fGate));
        EnsureGateShape(oGate, batch, seqLen, numHeads, nameof(oGate));

        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
        {
            var capturedQ = qProj;
            var capturedK = kProj;
            var capturedV = vProj;
            var capturedI = iGate;
            var capturedF = fGate;
            var capturedO = oGate;
            int capturedNumHeads = numHeads;
            return scope.RecordVariadic(
                LazyNodeType.Custom,
                "XLstmScan",
                new[] { qProj, kProj, vProj, iGate, fGate, oGate },
                new[] { batch, seqLen, modelDim },
                (eng, output) =>
                {
                    var result = eng.XLstmScanForward(
                        capturedQ, capturedK, capturedV, capturedI, capturedF, capturedO,
                        capturedNumHeads);
                    DirectGpuTensorEngine.CopyResultInto(eng, result, output);
                },
                XLstmScanBackward<T>,
                new object[] { numHeads });
        }

        var output = new Tensor<T>(new[] { batch, seqLen, modelDim });

        if (typeof(T) == typeof(double))
        {
            XLstmForwardDouble(
                (double[])(object)qProj.GetDataArray()!, (double[])(object)kProj.GetDataArray()!,
                (double[])(object)vProj.GetDataArray()!, (double[])(object)iGate.GetDataArray()!,
                (double[])(object)fGate.GetDataArray()!, (double[])(object)oGate.GetDataArray()!,
                (double[])(object)output.GetDataArrayForWrite(), batch, seqLen, modelDim, numHeads, headDim);
        }
        else
        {
            XLstmForwardGeneric<T>(
                qProj.GetDataArray()!, kProj.GetDataArray()!, vProj.GetDataArray()!,
                iGate.GetDataArray()!, fGate.GetDataArray()!, oGate.GetDataArray()!,
                output.GetDataArrayForWrite(), batch, seqLen, modelDim, numHeads, headDim);
        }

        if (DifferentiableOps.IsRecording<T>())
        {
            DifferentiableOps.RecordIfActive<T>(
                "XLstmScan", output,
                new[] { qProj, kProj, vProj, iGate, fGate, oGate },
                XLstmScanBackward<T>,
                savedState: new object[] { numHeads });
        }

        return output;
    }

    // ── Double fast path ─────────────────────────────────────────────────────────────────
    [MethodImpl(Hot)]
    private static void XLstmForwardDouble(
        double[] Q, double[] K, double[] V, double[] I, double[] F, double[] O, double[] outp,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        int hh = headDim * headDim;
        double kappa = 1.0 / Math.Sqrt(headDim);
        // Each (batch, head) pair is independent (private state/scratch, disjoint outputs); parallelize
        // lock-free over the combined (b*numHeads) axis. See GlaForwardDouble.
        var pool = ArrayPool<double>.Shared;
        CpuParallelSettings.ParallelForChunks(batch * numHeads, GlaBhGrain, [MethodImpl(Hot)] (bhStart, bhCount) =>
        {
            var C = pool.Rent(hh);
            var n = pool.Rent(headDim);
            try
            {
            int bhEnd = bhStart + bhCount;
            for (int bh = bhStart; bh < bhEnd; bh++)
            {
                int b = bh / numHeads;
                int h = bh % numHeads;
                Array.Clear(C, 0, hh);
                Array.Clear(n, 0, headDim);
                double stab = 0.0;
                int hOff = h * headDim;
                for (int t = 0; t < seqLen; t++)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gOff = (b * seqLen + t) * numHeads + h; // scalar-per-head gate offset
                    double iv = I[gOff]; if (iv > XLstmIGateClamp) iv = XLstmIGateClamp;
                    double f = F[gOff], o = O[gOff];
                    stab = Math.Max(f * stab, iv); // exp(m_t) of the official stabilized form
                    for (int di = 0; di < headDim; di++)
                    {
                        double kSdi = K[baseOff + di] * kappa;
                        n[di] = f * n[di] + iv * kSdi;
                        double vv = V[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            C[srow + ki] = f * C[srow + ki] + iv * vv * (K[baseOff + ki] * kappa);
                    }
                    double nq = 0.0;
                    for (int j = 0; j < headDim; j++) nq += n[j] * Q[baseOff + j];
                    double nf = Math.Abs(nq); if (nf < 1.0) nf = 1.0;
                    nf += XLstmNormalizerEpsilon * stab;
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        double num = 0.0;
                        for (int ki = 0; ki < headDim; ki++) num += C[srow + ki] * Q[baseOff + ki];
                        outp[baseOff + di] = o * num / nf;
                    }
                }
            }
            }
            finally
            {
                pool.Return(C);
                pool.Return(n);
            }
        });
    }

    [MethodImpl(Hot)]
    private static void XLstmBackwardDouble(
        double[] dOut, double[] Q, double[] K, double[] V, double[] I, double[] F, double[] O,
        double[] dQ, double[] dK, double[] dV, double[] dI, double[] dF, double[] dO,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        int hh = headDim * headDim;
        double kappa = 1.0 / Math.Sqrt(headDim);
        // Lock-free over the independent (b*numHeads) axis with per-chunk scratch; see GlaBackwardDouble.
        var pool = ArrayPool<double>.Shared;
        int cTrajLen = seqLen * hh;
        int nTrajLen = seqLen * headDim;
        CpuParallelSettings.ParallelForChunks(batch * numHeads, GlaBhGrain, [MethodImpl(Hot)] (bhStart, bhCount) =>
        {
            var Ctraj = pool.Rent(cTrajLen);        // pre-update C entering step t
            var ntraj = pool.Rent(nTrajLen);        // pre-update n entering step t
            var C = pool.Rent(hh);
            var n = pool.Rent(headDim);
            var dC = pool.Rent(hh);
            var dN = pool.Rent(headDim);
            var dKS = pool.Rent(headDim);
            // Both dCp/dNp are fully overwritten each step before being read (per-step scratch).
            var dCp = pool.Rent(hh);
            var dNp = pool.Rent(headDim);
            var etraj = pool.Rent(seqLen);   // stabilizer m_t entering step t
            try
            {
            int bhEnd = bhStart + bhCount;
            for (int bh = bhStart; bh < bhEnd; bh++)
            {
                int b = bh / numHeads;
                int h = bh % numHeads;
                int hOff = h * headDim;

                // Forward recompute, saving the pre-update C/n entering each step.
                Array.Clear(C, 0, hh); Array.Clear(n, 0, headDim);
                double stab = 0.0;
                for (int t = 0; t < seqLen; t++)
                {
                    Array.Copy(C, 0, Ctraj, t * hh, hh);
                    Array.Copy(n, 0, ntraj, t * headDim, headDim);
                    etraj[t] = stab;
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gOff = (b * seqLen + t) * numHeads + h;
                    double iv = I[gOff]; if (iv > XLstmIGateClamp) iv = XLstmIGateClamp;
                    double f = F[gOff];
                    stab = Math.Max(f * stab, iv); // exp(m_t) of the official stabilized form
                    for (int di = 0; di < headDim; di++)
                    {
                        n[di] = f * n[di] + iv * (K[baseOff + di] * kappa);
                        double vv = V[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            C[srow + ki] = f * C[srow + ki] + iv * vv * (K[baseOff + ki] * kappa);
                    }
                }

                // Reverse sweep. dC/dN carry the adjoint of the POST-update state from t+1.
                Array.Clear(dC, 0, hh); Array.Clear(dN, 0, headDim);
                double gE = 0.0;
                for (int t = seqLen - 1; t >= 0; t--)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gOff = (b * seqLen + t) * numHeads + h;
                    double iv = I[gOff]; bool iClamped = iv > XLstmIGateClamp; if (iClamped) iv = XLstmIGateClamp;
                    double f = F[gOff], o = O[gOff];
                    int cpOff = t * hh, npOff = t * headDim;

                    // Recompute post-update C_t, n_t, nq, nf for this step.
                    // (Reuse C/n buffers as scratch for the post-update state.)
                    double nq = 0.0;
                    for (int di = 0; di < headDim; di++)
                    {
                        double nCur = f * ntraj[npOff + di] + iv * (K[baseOff + di] * kappa);
                        n[di] = nCur;
                        nq += nCur * Q[baseOff + di];
                    }
                    for (int di = 0; di < headDim; di++)
                    {
                        double vv = V[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            C[srow + ki] = f * Ctraj[cpOff + srow + ki] + iv * vv * (K[baseOff + ki] * kappa);
                    }
                    double absnq = Math.Abs(nq);
                    double nf = absnq < 1.0 ? 1.0 : absnq;
                    double ePrev = etraj[t];
                    nf += XLstmNormalizerEpsilon * Math.Max(f * ePrev, iv);
                    double dNfSign = absnq > 1.0 ? (nq > 0 ? 1.0 : -1.0) : 0.0; // d(nf)/d(nq)

                    // Output backward: h[di] = o*num[di]/nf, num[di] = sum_ki C_t[di,ki]*Q[ki].
                    double dO_acc = 0.0, dnf = 0.0;
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        double dh = dOut[baseOff + di];
                        double num = 0.0;
                        for (int ki = 0; ki < headDim; ki++) num += C[srow + ki] * Q[baseOff + ki];
                        dO_acc += dh * num / nf;
                        double dNum = dh * o / nf;
                        dnf += dh * o * num * (-1.0 / (nf * nf));
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            dC[srow + ki] += dNum * Q[baseOff + ki];
                            dQ[baseOff + ki] += dNum * C[srow + ki];
                        }
                    }
                    dO[gOff] += dO_acc;

                    // nf = max(|nq|,1) + eps * exp(m_t), whose eps term does not depend on nq; nq = sum_j n_t[j]*Q[j].
                    double dnq = dnf * dNfSign;
                    for (int j = 0; j < headDim; j++)
                    {
                        dN[j] += dnq * Q[baseOff + j];
                        dQ[baseOff + j] += dnq * n[j];
                    }

                    // State-update backward. dC/dN now hold the full adjoint of C_t/n_t.
                    Array.Clear(dKS, 0, headDim);
                    double dF_acc = 0.0, dI_acc = 0.0;
                    double gE_t = gE + XLstmNormalizerEpsilon * dnf; // d(loss)/d(exp(m_t)) through the eps * exp(m_t) normalizer term
                    if (f * ePrev >= iv) { dF_acc += gE_t * ePrev; gE = gE_t * f; } else { dI_acc += gE_t; gE = 0.0; }
                    // C_t[di,ki] = f*Cp[di,ki] + iv*V[di]*kS[ki].
                    // dCp/dNp hoisted above; every element is written below before
                    // the Array.Copy carry, so no per-step clear is needed.
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        double vv = V[baseOff + di];
                        double dVacc = 0.0;
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            double dCt = dC[srow + ki];
                            double kSki = K[baseOff + ki] * kappa;
                            dF_acc += dCt * Ctraj[cpOff + srow + ki];
                            dCp[srow + ki] = dCt * f;
                            dI_acc += dCt * vv * kSki;
                            dVacc += dCt * iv * kSki;
                            dKS[ki] += dCt * iv * vv;
                        }
                        dV[baseOff + di] += dVacc;
                    }
                    // n_t[di] = f*np[di] + iv*kS[di].
                    for (int di = 0; di < headDim; di++)
                    {
                        double dNt = dN[di];
                        dF_acc += dNt * ntraj[npOff + di];
                        dNp[di] = dNt * f;
                        dI_acc += dNt * (K[baseOff + di] * kappa);
                        dKS[di] += dNt * iv;
                    }
                    // kS[j] = kappa*K[j].
                    for (int j = 0; j < headDim; j++) dK[baseOff + j] += dKS[j] * kappa;

                    // i gate clamp: gradient passes through only when not clamped.
                    dI[gOff] += iClamped ? 0.0 : dI_acc;
                    dF[gOff] += dF_acc;

                    // Carry adjoints to the previous step.
                    Array.Copy(dCp, 0, dC, 0, hh);
                    Array.Copy(dNp, 0, dN, 0, headDim);
                }
            }
            }
            finally
            {
                pool.Return(Ctraj);
                pool.Return(ntraj);
                pool.Return(C);
                pool.Return(n);
                pool.Return(dC);
                pool.Return(dN);
                pool.Return(dKS);
                pool.Return(dCp);
                pool.Return(dNp);
                pool.Return(etraj);
            }
        });
    }

    // ── Generic-T path ───────────────────────────────────────────────────────────────────
    [ScalarKernel("The xLSTM recurrence for element types without a specialized path: each step reads the state the previous step wrote, so it runs one (batch, head) scalar chain at a time.")]
    private static void XLstmForwardGeneric<T>(
        T[] Q, T[] K, T[] V, T[] I, T[] F, T[] O, T[] outp,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int hh = headDim * headDim;
        T kappa = ops.FromDouble(1.0 / Math.Sqrt(headDim));
        T clamp = ops.FromDouble(XLstmIGateClamp);
        T eps = ops.FromDouble(XLstmNormalizerEpsilon);
        T one = ops.One;
        var pool = ArrayPool<T>.Shared;
        bool clear = AiDotNet.Tensors.Helpers.PooledArrayReferences<T>.ContainsReferences;
        CpuParallelSettings.ParallelForChunks(batch * numHeads, GlaBhGrain, (bhStart, bhCount) =>
        {
            var C = pool.Rent(hh);
            var n = pool.Rent(headDim);
            try
            {
            int bhEnd = bhStart + bhCount;
            for (int bh = bhStart; bh < bhEnd; bh++)
            {
                int b = bh / numHeads;
                int h = bh % numHeads;
                for (int i = 0; i < hh; i++) C[i] = ops.Zero;
                for (int di = 0; di < headDim; di++) n[di] = ops.Zero;
                T stab = ops.Zero;
                int hOff = h * headDim;
                for (int t = 0; t < seqLen; t++)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gOff = (b * seqLen + t) * numHeads + h; // scalar-per-head gate offset
                    T iv = I[gOff]; if (ops.GreaterThan(iv, clamp)) iv = clamp;
                    T f = F[gOff], o = O[gOff];
                    stab = ops.GreaterThan(iv, ops.Multiply(f, stab)) ? iv : ops.Multiply(f, stab); // exp(m_t) of the official stabilized form
                    for (int di = 0; di < headDim; di++)
                    {
                        T kSdi = ops.Multiply(K[baseOff + di], kappa);
                        n[di] = ops.Add(ops.Multiply(f, n[di]), ops.Multiply(iv, kSdi));
                        T vv = V[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            C[srow + ki] = ops.Add(ops.Multiply(f, C[srow + ki]),
                                ops.Multiply(iv, ops.Multiply(vv, ops.Multiply(K[baseOff + ki], kappa))));
                    }
                    T nq = ops.Zero;
                    for (int j = 0; j < headDim; j++) nq = ops.Add(nq, ops.Multiply(n[j], Q[baseOff + j]));
                    T absnq = ops.Abs(nq);
                    T nf = ops.GreaterThan(absnq, one) ? absnq : one;
                    nf = ops.Add(nf, ops.Multiply(eps, stab));
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        T num = ops.Zero;
                        for (int ki = 0; ki < headDim; ki++) num = ops.Add(num, ops.Multiply(C[srow + ki], Q[baseOff + ki]));
                        outp[baseOff + di] = ops.Divide(ops.Multiply(o, num), nf);
                    }
                }
            }
            }
            finally
            {
                pool.Return(C, clear);
                pool.Return(n, clear);
            }
        });
    }

    [ScalarKernel("The xLSTM recurrence for element types without a specialized path: each step reads the state the previous step wrote, so it runs one (batch, head) scalar chain at a time.")]
    private static void XLstmBackwardGeneric<T>(
        T[] dOut, T[] Q, T[] K, T[] V, T[] I, T[] F, T[] O,
        T[] dQ, T[] dK, T[] dV, T[] dI, T[] dF, T[] dO,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int hh = headDim * headDim;
        T kappa = ops.FromDouble(1.0 / Math.Sqrt(headDim));
        T clamp = ops.FromDouble(XLstmIGateClamp);
        T eps = ops.FromDouble(XLstmNormalizerEpsilon);
        T one = ops.One, zero = ops.Zero;
        var pool = ArrayPool<T>.Shared;
        bool clear = AiDotNet.Tensors.Helpers.PooledArrayReferences<T>.ContainsReferences;
        int cTrajLen = seqLen * hh;
        int nTrajLen = seqLen * headDim;
        CpuParallelSettings.ParallelForChunks(batch * numHeads, GlaBhGrain, (bhStart, bhCount) =>
        {
            var Ctraj = pool.Rent(cTrajLen);
            var ntraj = pool.Rent(nTrajLen);
            var C = pool.Rent(hh);
            var n = pool.Rent(headDim);
            var dC = pool.Rent(hh);
            var dN = pool.Rent(headDim);
            var dKS = pool.Rent(headDim);
            var dCp = pool.Rent(hh);
            var dNp = pool.Rent(headDim);
            var etraj = pool.Rent(seqLen);   // stabilizer m_t entering step t
            try
            {
            int bhEnd = bhStart + bhCount;
            for (int bh = bhStart; bh < bhEnd; bh++)
            {
                int b = bh / numHeads;
                int h = bh % numHeads;
                int hOff = h * headDim;
                for (int i = 0; i < hh; i++) C[i] = zero;
                for (int di = 0; di < headDim; di++) n[di] = zero;
                T stab = zero;
                for (int t = 0; t < seqLen; t++)
                {
                    Array.Copy(C, 0, Ctraj, t * hh, hh);
                    Array.Copy(n, 0, ntraj, t * headDim, headDim);
                    etraj[t] = stab;
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gOff = (b * seqLen + t) * numHeads + h;
                    T iv = I[gOff]; if (ops.GreaterThan(iv, clamp)) iv = clamp;
                    T f = F[gOff];
                    stab = ops.GreaterThan(iv, ops.Multiply(f, stab)) ? iv : ops.Multiply(f, stab); // exp(m_t) of the official stabilized form
                    for (int di = 0; di < headDim; di++)
                    {
                        n[di] = ops.Add(ops.Multiply(f, n[di]), ops.Multiply(iv, ops.Multiply(K[baseOff + di], kappa)));
                        T vv = V[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            C[srow + ki] = ops.Add(ops.Multiply(f, C[srow + ki]),
                                ops.Multiply(iv, ops.Multiply(vv, ops.Multiply(K[baseOff + ki], kappa))));
                    }
                }

                for (int i = 0; i < hh; i++) dC[i] = zero;
                for (int di = 0; di < headDim; di++) dN[di] = zero;
                T gE = zero;
                for (int t = seqLen - 1; t >= 0; t--)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gOff = (b * seqLen + t) * numHeads + h;
                    T iv = I[gOff]; bool iClamped = ops.GreaterThan(iv, clamp); if (iClamped) iv = clamp;
                    T f = F[gOff], o = O[gOff];
                    int cpOff = t * hh, npOff = t * headDim;

                    T nq = zero;
                    for (int di = 0; di < headDim; di++)
                    {
                        T nCur = ops.Add(ops.Multiply(f, ntraj[npOff + di]), ops.Multiply(iv, ops.Multiply(K[baseOff + di], kappa)));
                        n[di] = nCur;
                        nq = ops.Add(nq, ops.Multiply(nCur, Q[baseOff + di]));
                    }
                    for (int di = 0; di < headDim; di++)
                    {
                        T vv = V[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            C[srow + ki] = ops.Add(ops.Multiply(f, Ctraj[cpOff + srow + ki]),
                                ops.Multiply(iv, ops.Multiply(vv, ops.Multiply(K[baseOff + ki], kappa))));
                    }
                    T absnq = ops.Abs(nq);
                    bool over = ops.GreaterThan(absnq, one);
                    T nf = over ? absnq : one;
                    T ePrev = etraj[t];
                    nf = ops.Add(nf, ops.Multiply(eps, ops.GreaterThan(iv, ops.Multiply(f, ePrev)) ? iv : ops.Multiply(f, ePrev)));
                    T dNfSign = over ? (ops.GreaterThan(nq, zero) ? one : ops.FromDouble(-1.0)) : zero;
                    T invNf = ops.Divide(one, nf);
                    T negInvNf2 = ops.Negate(ops.Divide(one, ops.Multiply(nf, nf)));

                    T dO_acc = zero, dnf = zero;
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        T dh = dOut[baseOff + di];
                        T num = zero;
                        for (int ki = 0; ki < headDim; ki++) num = ops.Add(num, ops.Multiply(C[srow + ki], Q[baseOff + ki]));
                        dO_acc = ops.Add(dO_acc, ops.Multiply(dh, ops.Multiply(num, invNf)));
                        T dNum = ops.Multiply(dh, ops.Multiply(o, invNf));
                        dnf = ops.Add(dnf, ops.Multiply(ops.Multiply(dh, ops.Multiply(o, num)), negInvNf2));
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            dC[srow + ki] = ops.Add(dC[srow + ki], ops.Multiply(dNum, Q[baseOff + ki]));
                            dQ[baseOff + ki] = ops.Add(dQ[baseOff + ki], ops.Multiply(dNum, C[srow + ki]));
                        }
                    }
                    dO[gOff] = ops.Add(dO[gOff], dO_acc);

                    T dnq = ops.Multiply(dnf, dNfSign);
                    for (int j = 0; j < headDim; j++)
                    {
                        dN[j] = ops.Add(dN[j], ops.Multiply(dnq, Q[baseOff + j]));
                        dQ[baseOff + j] = ops.Add(dQ[baseOff + j], ops.Multiply(dnq, n[j]));
                    }

                    for (int j = 0; j < headDim; j++) dKS[j] = zero;
                    for (int i = 0; i < hh; i++) dCp[i] = zero;
                    for (int di = 0; di < headDim; di++) dNp[di] = zero;
                    T dF_acc = zero, dI_acc = zero;
                    T gE_t = ops.Add(gE, ops.Multiply(eps, dnf)); // d(loss)/d(exp(m_t)) through the eps * exp(m_t) normalizer term
                    if (!ops.GreaterThan(iv, ops.Multiply(f, ePrev))) { dF_acc = ops.Add(dF_acc, ops.Multiply(gE_t, ePrev)); gE = ops.Multiply(gE_t, f); }
                    else { dI_acc = ops.Add(dI_acc, gE_t); gE = zero; }
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        T vv = V[baseOff + di];
                        T dVacc = zero;
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            T dCt = dC[srow + ki];
                            T kSki = ops.Multiply(K[baseOff + ki], kappa);
                            dF_acc = ops.Add(dF_acc, ops.Multiply(dCt, Ctraj[cpOff + srow + ki]));
                            dCp[srow + ki] = ops.Multiply(dCt, f);
                            dI_acc = ops.Add(dI_acc, ops.Multiply(dCt, ops.Multiply(vv, kSki)));
                            dVacc = ops.Add(dVacc, ops.Multiply(dCt, ops.Multiply(iv, kSki)));
                            dKS[ki] = ops.Add(dKS[ki], ops.Multiply(dCt, ops.Multiply(iv, vv)));
                        }
                        dV[baseOff + di] = ops.Add(dV[baseOff + di], dVacc);
                    }
                    for (int di = 0; di < headDim; di++)
                    {
                        T dNt = dN[di];
                        dF_acc = ops.Add(dF_acc, ops.Multiply(dNt, ntraj[npOff + di]));
                        dNp[di] = ops.Multiply(dNt, f);
                        dI_acc = ops.Add(dI_acc, ops.Multiply(dNt, ops.Multiply(K[baseOff + di], kappa)));
                        dKS[di] = ops.Add(dKS[di], ops.Multiply(dNt, iv));
                    }
                    for (int j = 0; j < headDim; j++) dK[baseOff + j] = ops.Add(dK[baseOff + j], ops.Multiply(dKS[j], kappa));

                    if (!iClamped) dI[gOff] = ops.Add(dI[gOff], dI_acc);
                    dF[gOff] = ops.Add(dF[gOff], dF_acc);

                    Array.Copy(dCp, 0, dC, 0, hh);
                    Array.Copy(dNp, 0, dN, 0, headDim);
                }
            }
            }
            finally
            {
                pool.Return(Ctraj, clear);
                pool.Return(ntraj, clear);
                pool.Return(C, clear);
                pool.Return(n, clear);
                pool.Return(dC, clear);
                pool.Return(dN, clear);
                pool.Return(dKS, clear);
                pool.Return(dCp, clear);
                pool.Return(dNp, clear);
                pool.Return(etraj, clear);
            }
        });
    }

    protected static void XLstmScanBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int numHeads = (int)savedState[0];
        // Under create-graph the gradient must itself be differentiable: differentiate the scan written as recorded ops.
        if (BackwardFunctions<T>.CreatesGraph && XLstmScanBackwardCreateGraph<T>(gradOutput, inputs, engine, grads, numHeads))
            return;
        if (typeof(T) != typeof(double) && engine.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            gpu.XLstmDeviceBackward(gradOutput, inputs, numHeads, grads);
            return;
        }
        var qProj = inputs[0];
        var kProj = inputs[1];
        var vProj = inputs[2];
        var iGate = inputs[3];
        var fGate = inputs[4];
        var oGate = inputs[5];

        int batch = qProj.Shape[0];
        int seqLen = qProj.Shape[1];
        int modelDim = qProj.Shape[2];
        int headDim = modelDim / numHeads;

        var dQ = new Tensor<T>(new[] { batch, seqLen, modelDim });
        var dK = new Tensor<T>(new[] { batch, seqLen, modelDim });
        var dV = new Tensor<T>(new[] { batch, seqLen, modelDim });
        var dI = new Tensor<T>(new[] { batch, seqLen, numHeads }); // scalar-per-head gates
        var dF = new Tensor<T>(new[] { batch, seqLen, numHeads });
        var dO = new Tensor<T>(new[] { batch, seqLen, numHeads });

        if (typeof(T) == typeof(double))
        {
            XLstmBackwardDouble(
                (double[])(object)gradOutput.GetDataArray()!,
                (double[])(object)qProj.GetDataArray()!, (double[])(object)kProj.GetDataArray()!,
                (double[])(object)vProj.GetDataArray()!, (double[])(object)iGate.GetDataArray()!,
                (double[])(object)fGate.GetDataArray()!, (double[])(object)oGate.GetDataArray()!,
                (double[])(object)dQ.GetDataArray()!, (double[])(object)dK.GetDataArray()!,
                (double[])(object)dV.GetDataArray()!, (double[])(object)dI.GetDataArray()!,
                (double[])(object)dF.GetDataArray()!, (double[])(object)dO.GetDataArray()!,
                batch, seqLen, modelDim, numHeads, headDim);
        }
        else
        {
            XLstmBackwardGeneric<T>(
                gradOutput.GetDataArray()!,
                qProj.GetDataArray()!, kProj.GetDataArray()!, vProj.GetDataArray()!,
                iGate.GetDataArray()!, fGate.GetDataArray()!, oGate.GetDataArray()!,
                dQ.GetDataArray()!, dK.GetDataArray()!, dV.GetDataArray()!,
                dI.GetDataArray()!, dF.GetDataArray()!, dO.GetDataArray()!,
                batch, seqLen, modelDim, numHeads, headDim);
        }

        if (DifferentiableOps.IsGradientRequired(qProj)) DifferentiableOps.AccumulateGrad(grads, qProj, dQ, engine);
        if (DifferentiableOps.IsGradientRequired(kProj)) DifferentiableOps.AccumulateGrad(grads, kProj, dK, engine);
        if (DifferentiableOps.IsGradientRequired(vProj)) DifferentiableOps.AccumulateGrad(grads, vProj, dV, engine);
        if (DifferentiableOps.IsGradientRequired(iGate)) DifferentiableOps.AccumulateGrad(grads, iGate, dI, engine);
        if (DifferentiableOps.IsGradientRequired(fGate)) DifferentiableOps.AccumulateGrad(grads, fGate, dF, engine);
        if (DifferentiableOps.IsGradientRequired(oGate)) DifferentiableOps.AccumulateGrad(grads, oGate, dO, engine);
    }

    // The create-graph path of XLstmScanBackward, kept out of it so its first-order path allocates no closure.
    private static bool XLstmScanBackwardCreateGraph<T>(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int numHeads)
        => BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => XLstmScanComposite(e, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], numHeads));

    // The mLSTM recurrence as recorded ops (see XLstmScanForward). The input gate's clamp and the normaliser's
    // max(|n·q|, 1) and the stabilizer's max(f E, i) select their branch through constant masks read from the values,
    // as their derivatives do.
    private static Tensor<T> XLstmScanComposite<T>(IEngine e, Tensor<T> qProj, Tensor<T> kProj, Tensor<T> vProj,
        Tensor<T> iGate, Tensor<T> fGate, Tensor<T> oGate, int numHeads)
    {
        int batch = qProj.Shape[0], seqLen = qProj.Shape[1], modelDim = qProj.Shape[2], headDim = modelDim / numHeads;
        double kappa = 1.0 / Math.Sqrt(headDim);
        Tensor<T> cell = RecordedOps<T>.Zeros(batch, numHeads, headDim, headDim);
        Tensor<T> norm = RecordedOps<T>.Zeros(batch, numHeads, headDim);
        Tensor<T> stab = RecordedOps<T>.Zeros(batch, numHeads, 1);
        Tensor<T> Vec(Tensor<T> x, int t) => RecordedOps<T>.R(e, RecordedOps<T>.At(e, x, 1, t), batch, numHeads, headDim);
        Tensor<T> Gate(Tensor<T> x, int t) => RecordedOps<T>.R(e, RecordedOps<T>.At(e, x, 1, t), batch, numHeads, 1);
        var ys = new List<Tensor<T>>(seqLen);
        for (int t = 0; t < seqLen; t++)
        {
            var iRaw = Gate(iGate, t);
            var keep = RecordedOps<T>.Constant(iRaw, v => v > XLstmIGateClamp ? 0.0 : 1.0);
            var i = e.TensorAdd(e.TensorMultiply(iRaw, keep),
                RecordedOps<T>.Constant(iRaw, v => v > XLstmIGateClamp ? XLstmIGateClamp : 0.0));
            var f = Gate(fGate, t);
            var o = Gate(oGate, t);
            var kS = RecordedOps<T>.Scale(e, Vec(kProj, t), kappa);
            var q = Vec(qProj, t);
            var decayed = RecordedOps<T>.Mul(e, f, stab);
            var gap = RecordedOps<T>.Sub(e, decayed, i);
            stab = e.TensorAdd(RecordedOps<T>.Mul(e, decayed, RecordedOps<T>.Constant(gap, v => v >= 0 ? 1.0 : 0.0)),
                RecordedOps<T>.Mul(e, i, RecordedOps<T>.Constant(gap, v => v >= 0 ? 0.0 : 1.0)));
            norm = e.TensorAdd(RecordedOps<T>.Mul(e, f, norm), RecordedOps<T>.Mul(e, i, kS));
            var write = RecordedOps<T>.Mul(e,
                RecordedOps<T>.R(e, Vec(vProj, t), batch, numHeads, headDim, 1), RecordedOps<T>.R(e, kS, batch, numHeads, 1, headDim));
            var f4 = RecordedOps<T>.R(e, f, batch, numHeads, 1, 1);
            var i4 = RecordedOps<T>.R(e, i, batch, numHeads, 1, 1);
            cell = e.TensorAdd(RecordedOps<T>.Mul(e, f4, cell), RecordedOps<T>.Mul(e, i4, write));
            var nq = RecordedOps<T>.Sum(e, e.TensorMultiply(norm, q), 2, keep: true);                     // [B, H, 1]
            var sign = RecordedOps<T>.Constant(nq, v => Math.Abs(v) >= 1.0 ? (v < 0 ? -1.0 : 1.0) : 0.0);
            var floor = RecordedOps<T>.Constant(nq, v => Math.Abs(v) >= 1.0 ? 0.0 : 1.0);
            var nf = e.TensorAdd(e.TensorAdd(e.TensorMultiply(nq, sign), floor), RecordedOps<T>.Scale(e, stab, XLstmNormalizerEpsilon));
            var num = RecordedOps<T>.Sum(e, RecordedOps<T>.Mul(e, cell, RecordedOps<T>.R(e, q, batch, numHeads, 1, headDim)), 3, keep: false);
            var h = RecordedOps<T>.Div(e, RecordedOps<T>.Mul(e, o, num), nf);
            ys.Add(RecordedOps<T>.R(e, h, batch, modelDim));
        }
        return RecordedOps<T>.Stack(e, ys, 1);
    }
}
