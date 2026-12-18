// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Shared host (CPU) reference implementations of the fused recurrence scans (#1464),
// used as the correct fallback by GPU backends that do not yet ship a native compute
// shader for these ops (Metal / Vulkan / WebGPU follow the same CPU-fallback precedent
// their LstmForwardSequence already uses). The math mirrors the CpuEngine.*Scan kernels
// exactly so GPU-vs-CPU parity holds bit-for-bit on these backends.

using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.Cpu;

internal static class RecurrenceCpuKernels
{
    /// <summary>
    /// Gated Linear Attention forward. q/k/v: [batch, seqLen, modelDim];
    /// gate: [batch, seqLen, numHeads]; output: [batch, seqLen, modelDim].
    ///   S_t[di,ki] = g_t * S_{t-1}[di,ki] + V_t[di] * K_t[ki]
    ///   O_t[di]    = sum_ki S_t[di,ki] * Q_t[ki]
    /// </summary>
    public static void GlaForward(
        float[] q, float[] k, float[] v, float[] gate, float[] output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        int hh = headDim * headDim;
        var s = new float[hh];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < numHeads; h++)
            {
                Array.Clear(s, 0, hh);
                int hOff = h * headDim;
                for (int t = 0; t < seqLen; t++)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    float g = gate[(b * seqLen + t) * numHeads + h];
                    for (int di = 0; di < headDim; di++)
                    {
                        float vd = v[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            s[srow + ki] = g * s[srow + ki] + vd * k[baseOff + ki];
                    }
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        float o = 0.0f;
                        for (int ki = 0; ki < headDim; ki++)
                            o += s[srow + ki] * q[baseOff + ki];
                        output[baseOff + di] = o;
                    }
                }
            }
    }

    /// <summary>
    /// Gated Linear Attention BPTT backward. dQ/dK/dV: [batch, seqLen, modelDim];
    /// dG: [batch, seqLen, numHeads]. All grad outputs are overwritten (not accumulated).
    /// </summary>
    public static void GlaBackward(
        float[] dOut, float[] q, float[] k, float[] v, float[] gate,
        float[] dQ, float[] dK, float[] dV, float[] dG,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        Array.Clear(dQ, 0, dQ.Length);
        Array.Clear(dK, 0, dK.Length);
        Array.Clear(dV, 0, dV.Length);
        Array.Clear(dG, 0, dG.Length);

        int hh = headDim * headDim;
        var straj = new float[seqLen * hh];
        var s = new float[hh];
        var dS = new float[hh];

        for (int b = 0; b < batch; b++)
            for (int h = 0; h < numHeads; h++)
            {
                int hOff = h * headDim;

                Array.Clear(s, 0, hh);
                for (int t = 0; t < seqLen; t++)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    float g = gate[(b * seqLen + t) * numHeads + h];
                    for (int di = 0; di < headDim; di++)
                    {
                        float vd = v[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            s[srow + ki] = g * s[srow + ki] + vd * k[baseOff + ki];
                    }
                    Array.Copy(s, 0, straj, t * hh, hh);
                }

                Array.Clear(dS, 0, hh);
                for (int t = seqLen - 1; t >= 0; t--)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gOff = (b * seqLen + t) * numHeads + h;
                    int stOff = t * hh;
                    int sprevOff = (t - 1) * hh;
                    float g = gate[gOff];

                    for (int di = 0; di < headDim; di++)
                    {
                        float dOutVal = dOut[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            float sval = straj[stOff + srow + ki];
                            dQ[baseOff + ki] += dOutVal * sval;
                            dS[srow + ki] += dOutVal * q[baseOff + ki];
                        }
                    }

                    float dg = 0.0f;
                    for (int di = 0; di < headDim; di++)
                    {
                        float vd = v[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            float dStv = dS[srow + ki];
                            float sprev = t > 0 ? straj[sprevOff + srow + ki] : 0.0f;
                            dg += dStv * sprev;
                            dK[baseOff + ki] += dStv * vd;
                            dV[baseOff + di] += dStv * k[baseOff + ki];
                        }
                    }
                    dG[gOff] += dg;

                    for (int i = 0; i < hh; i++) dS[i] *= g;
                }
            }
    }

    /// <summary>
    /// Gated DeltaNet (delta-rule) forward. q/k/v: [batch, seqLen, modelDim];
    /// alpha (forget) / beta (write): [batch, seqLen, numHeads]; output: [batch, seqLen, modelDim].
    ///   sK[di]     = sum_ki S[di,ki] * (kappa*K[ki])
    ///   S[di,ki]  := alpha * S[di,ki] + beta*(V[di]-sK[di]) * (kappa*K[ki])
    ///   O[di]      = sum_ki S[di,ki] * Q[ki]
    /// </summary>
    public static void GatedDeltaNetForward(
        float[] q, float[] k, float[] v, float[] alpha, float[] beta, float[] output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        int hh = headDim * headDim;
        float kappa = 1.0f / MathF.Sqrt(headDim);
        var s = new float[hh];
        var sK = new float[headDim];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < numHeads; h++)
            {
                Array.Clear(s, 0, hh);
                int hOff = h * headDim;
                for (int t = 0; t < seqLen; t++)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gIdx = (b * seqLen + t) * numHeads + h;
                    float a = alpha[gIdx], bet = beta[gIdx];
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        float acc = 0.0f;
                        for (int ki = 0; ki < headDim; ki++) acc += s[srow + ki] * (k[baseOff + ki] * kappa);
                        sK[di] = acc;
                    }
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        float bd = bet * (v[baseOff + di] - sK[di]);
                        for (int ki = 0; ki < headDim; ki++)
                            s[srow + ki] = a * s[srow + ki] + bd * (k[baseOff + ki] * kappa);
                    }
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        float o = 0.0f;
                        for (int ki = 0; ki < headDim; ki++) o += s[srow + ki] * q[baseOff + ki];
                        output[baseOff + di] = o;
                    }
                }
            }
    }

    /// <summary>
    /// RG-LRU (real-gated linear recurrent unit) forward. value/recGate/inpGate: [batch, seqLen, recDim];
    /// decay: [recDim]. base = sigmoid(-decay); a = recGate*base; h = a*h + sqrt(max(0,1-a^2))*(inpGate*value).
    /// </summary>
    public static void RgLruForward(
        float[] value, float[] recGate, float[] inpGate, float[] decay, float[] output,
        int batch, int seqLen, int recDim)
    {
        var baseDecay = new float[recDim];
        for (int c = 0; c < recDim; c++) baseDecay[c] = 1.0f / (1.0f + MathF.Exp(decay[c])); // sigmoid(-decay)
        var h = new float[recDim];
        for (int b = 0; b < batch; b++)
        {
            Array.Clear(h, 0, recDim);
            for (int t = 0; t < seqLen; t++)
            {
                int off = (b * seqLen + t) * recDim;
                for (int c = 0; c < recDim; c++)
                {
                    float a = recGate[off + c] * baseDecay[c];
                    float om = 1.0f - a * a;
                    float s = om > 0.0f ? MathF.Sqrt(om) : 0.0f;
                    float hv = a * h[c] + s * (inpGate[off + c] * value[off + c]);
                    h[c] = hv;
                    output[off + c] = hv;
                }
            }
        }
    }

    /// <summary>
    /// RWKV-4 time-mixing WKV forward. r/k/v: [batch, seqLen, modelDim]; timeDecay/timeFirst: [modelDim].
    /// Per-channel numerically-stable WKV recurrence (running max pp). out = sigmoid(r) * wkv.
    /// </summary>
    public static void Rwkv4WkvForward(
        float[] r, float[] k, float[] v, float[] timeDecay, float[] timeFirst, float[] output,
        int batch, int seqLen, int modelDim)
    {
        var w = new float[modelDim];
        for (int c = 0; c < modelDim; c++) w[c] = -MathF.Exp(timeDecay[c]);
        var aa = new float[modelDim];
        var bb = new float[modelDim];
        var pp = new float[modelDim];
        for (int b = 0; b < batch; b++)
        {
            Array.Clear(aa, 0, modelDim);
            Array.Clear(bb, 0, modelDim);
            for (int c = 0; c < modelDim; c++) pp[c] = float.NegativeInfinity;
            for (int t = 0; t < seqLen; t++)
            {
                int baseOff = (b * seqLen + t) * modelDim;
                for (int c = 0; c < modelDim; c++)
                {
                    float kk = k[baseOff + c];
                    float vv = v[baseOff + c];
                    float u = timeFirst[c];

                    float ww = u + kk;
                    float q = MathF.Max(pp[c], ww);
                    float e1 = MathF.Exp(pp[c] - q);
                    float e2 = MathF.Exp(ww - q);
                    float wkv = (e1 * aa[c] + e2 * vv) / (e1 * bb[c] + e2);
                    output[baseOff + c] = (1.0f / (1.0f + MathF.Exp(-r[baseOff + c]))) * wkv;

                    float ww2 = pp[c] + w[c];
                    float q2 = MathF.Max(ww2, kk);
                    float e1b = MathF.Exp(ww2 - q2);
                    float e2b = MathF.Exp(kk - q2);
                    aa[c] = e1b * aa[c] + e2b * vv;
                    bb[c] = e1b * bb[c] + e2b;
                    pp[c] = q2;
                }
            }
        }
    }

    /// <summary>
    /// Mamba selective scan forward. x/delta: [batch, seqLen, innerDim]; aLog: [innerDim, stateDim]
    /// (A = -exp(aLog)); bParam/cParam: [batch, seqLen, stateDim]; dParam: [innerDim].
    ///   aBar = exp(delta * A[di,ni]);  h[di,ni] := aBar*h[di,ni] + delta*B[ni]*x[di]
    ///   y[di] = sum_ni C[ni]*h[di,ni] + D[di]*x[di]
    /// </summary>
    public static void MambaSelectiveScanForward(
        float[] x, float[] delta, float[] aLog, float[] bParam, float[] cParam, float[] dParam, float[] output,
        int batch, int seqLen, int innerDim, int stateDim)
    {
        var negA = new float[innerDim * stateDim];
        for (int i = 0; i < negA.Length; i++) negA[i] = -MathF.Exp(aLog[i]);
        var h = new float[innerDim * stateDim];
        for (int b = 0; b < batch; b++)
        {
            Array.Clear(h, 0, h.Length);
            for (int t = 0; t < seqLen; t++)
            {
                int baseID = (b * seqLen + t) * innerDim;
                int baseSD = (b * seqLen + t) * stateDim;
                for (int di = 0; di < innerDim; di++)
                {
                    float dt = delta[baseID + di];
                    float xv = x[baseID + di];
                    int hrow = di * stateDim;
                    float y = 0.0f;
                    for (int ni = 0; ni < stateDim; ni++)
                    {
                        float aBar = MathF.Exp(dt * negA[hrow + ni]);
                        float hv = aBar * h[hrow + ni] + dt * bParam[baseSD + ni] * xv;
                        h[hrow + ni] = hv;
                        y += cParam[baseSD + ni] * hv;
                    }
                    output[baseID + di] = y + dParam[di] * xv;
                }
            }
        }
    }

    /// <summary>
    /// Mamba-2 SSD scan forward. x: [batch, seqLen, innerDim]; delta: [batch, seqLen, numHeads];
    /// aLog/dParam: [numHeads] (per head); bParam/cParam: [batch, seqLen, stateDim]. Per channel
    /// flatD = hi*headDim+di carries an independent state h[flatD, 0..stateDim).
    /// </summary>
    public static void Mamba2SsdScanForward(
        float[] x, float[] delta, float[] aLog, float[] bParam, float[] cParam, float[] dParam, float[] output,
        int batch, int seqLen, int innerDim, int numHeads, int headDim, int sd)
    {
        var negA = new float[numHeads];
        for (int hi = 0; hi < numHeads; hi++) negA[hi] = -MathF.Exp(aLog[hi]);
        var h = new float[innerDim * sd];
        for (int b = 0; b < batch; b++)
        {
            Array.Clear(h, 0, h.Length);
            for (int t = 0; t < seqLen; t++)
            {
                int btInner = (b * seqLen + t) * innerDim;
                int btState = (b * seqLen + t) * sd;
                int btHead = (b * seqLen + t) * numHeads;
                for (int hi = 0; hi < numHeads; hi++)
                {
                    float dt = delta[btHead + hi];
                    float aBar = MathF.Exp(dt * negA[hi]);
                    float dv = dParam[hi];
                    int dimStart = hi * headDim;
                    for (int di = 0; di < headDim; di++)
                    {
                        int flatD = dimStart + di;
                        float xv = x[btInner + flatD];
                        int hsBase = flatD * sd;
                        float y = 0.0f;
                        for (int n = 0; n < sd; n++)
                        {
                            float hNew = aBar * h[hsBase + n] + dt * bParam[btState + n] * xv;
                            h[hsBase + n] = hNew;
                            y += cParam[btState + n] * hNew;
                        }
                        output[btInner + flatD] = y + dv * xv;
                    }
                }
            }
        }
    }

    /// <summary>
    /// Fused linear (LM head) + cross-entropy with int targets, WITHOUT materializing the [N, vocab]
    /// logits. hidden: [N, d]; weight: [d, vocab]; bias: [vocab]; targetIds: [N]. Returns mean CE.
    /// </summary>
    public static float FusedLinearCeIndex(
        float[] hidden, float[] weight, float[] bias, int[] targetIds, int n, int d, int vocab)
    {
        if (n <= 0 || d <= 0 || vocab <= 0)
            throw new ArgumentOutOfRangeException(nameof(n), "Fused CE dimensions (n, d, vocab) must be positive.");
        double total = 0.0;
        for (int r = 0; r < n; r++)
        {
            int hRow = r * d;
            float max = float.NegativeInfinity;
            float logitTarget = 0.0f;
            int id = targetIds[r];
            if (id < 0 || id >= vocab)
                throw new ArgumentOutOfRangeException(nameof(targetIds), $"targetIds[{r}]={id} is out of range [0, {vocab}).");
            for (int vv = 0; vv < vocab; vv++)
            {
                float s = bias[vv];
                for (int j = 0; j < d; j++) s += hidden[hRow + j] * weight[j * vocab + vv];
                if (s > max) max = s;
                if (vv == id) logitTarget = s;
            }
            float sumExp = 0.0f;
            for (int vv = 0; vv < vocab; vv++)
            {
                float s = bias[vv];
                for (int j = 0; j < d; j++) s += hidden[hRow + j] * weight[j * vocab + vv];
                sumExp += MathF.Exp(s - max);
            }
            total += (max + MathF.Log(sumExp)) - logitTarget;
        }
        return (float)(total / n);
    }

    /// <summary>
    /// Fused linear (LM head) + cross-entropy with dense [N, vocab] soft targets.
    /// </summary>
    public static float FusedLinearCeDense(
        float[] hidden, float[] weight, float[] bias, float[] target, int n, int d, int vocab)
    {
        double total = 0.0;
        for (int r = 0; r < n; r++)
        {
            int hRow = r * d;
            int tRow = r * vocab;
            float max = float.NegativeInfinity;
            for (int vv = 0; vv < vocab; vv++)
            {
                float s = bias[vv];
                for (int j = 0; j < d; j++) s += hidden[hRow + j] * weight[j * vocab + vv];
                if (s > max) max = s;
            }
            float sumExp = 0.0f;
            for (int vv = 0; vv < vocab; vv++)
            {
                float s = bias[vv];
                for (int j = 0; j < d; j++) s += hidden[hRow + j] * weight[j * vocab + vv];
                sumExp += MathF.Exp(s - max);
            }
            float lse = max + MathF.Log(sumExp);
            float rowLoss = 0.0f;
            for (int vv = 0; vv < vocab; vv++)
            {
                float s = bias[vv];
                for (int j = 0; j < d; j++) s += hidden[hRow + j] * weight[j * vocab + vv];
                rowLoss += target[tRow + vv] * (s - lse);
            }
            total += -rowLoss;
        }
        return (float)(total / n);
    }

    private const float XLstmIGateClamp = 4.85e8f;
    // See CpuEngine.XLstmScan: the official normalizer max(|n q|, 1) + eps * exp(m_t) on the unstabilized states.
    private const float XLstmNormalizerEpsilon = 1e-6f;

    /// <summary>
    /// xLSTM (mLSTM) matrix-memory forward. q/k/v: [batch, seqLen, modelDim];
    /// i/f/o gates: [batch, seqLen, numHeads]; output: [batch, seqLen, modelDim].
    /// </summary>
    public static void XLstmForward(
        float[] q, float[] k, float[] v, float[] iGate, float[] fGate, float[] oGate, float[] output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        int hh = headDim * headDim;
        float kappa = 1.0f / MathF.Sqrt(headDim);
        var c = new float[hh];
        var n = new float[headDim];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < numHeads; h++)
            {
                Array.Clear(c, 0, hh);
                Array.Clear(n, 0, headDim);
                float stab = 0.0f;
                int hOff = h * headDim;
                for (int t = 0; t < seqLen; t++)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gOff = (b * seqLen + t) * numHeads + h;
                    float iv = iGate[gOff]; if (iv > XLstmIGateClamp) iv = XLstmIGateClamp;
                    float f = fGate[gOff], o = oGate[gOff];
                    stab = MathF.Max(f * stab, iv); // exp(m_t) of the official stabilized form
                    for (int di = 0; di < headDim; di++)
                    {
                        n[di] = f * n[di] + iv * (k[baseOff + di] * kappa);
                        float vv = v[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            c[srow + ki] = f * c[srow + ki] + iv * vv * (k[baseOff + ki] * kappa);
                    }
                    float nq = 0.0f;
                    for (int j = 0; j < headDim; j++) nq += n[j] * q[baseOff + j];
                    float nf = MathF.Abs(nq); if (nf < 1.0f) nf = 1.0f;
                    nf += XLstmNormalizerEpsilon * stab;
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        float num = 0.0f;
                        for (int ki = 0; ki < headDim; ki++) num += c[srow + ki] * q[baseOff + ki];
                        output[baseOff + di] = o * num / nf;
                    }
                }
            }
    }

    /// <summary>
    /// xLSTM BPTT backward. dQ/dK/dV: [batch, seqLen, modelDim];
    /// dI/dF/dO: [batch, seqLen, numHeads]. All grad outputs are overwritten.
    /// </summary>
    public static void XLstmBackward(
        float[] dOut, float[] q, float[] k, float[] v, float[] iGate, float[] fGate, float[] oGate,
        float[] dQ, float[] dK, float[] dV, float[] dI, float[] dF, float[] dO,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        Array.Clear(dQ, 0, dQ.Length); Array.Clear(dK, 0, dK.Length); Array.Clear(dV, 0, dV.Length);
        Array.Clear(dI, 0, dI.Length); Array.Clear(dF, 0, dF.Length); Array.Clear(dO, 0, dO.Length);

        int hh = headDim * headDim;
        float kappa = 1.0f / MathF.Sqrt(headDim);
        var ctraj = new float[seqLen * hh];
        var ntraj = new float[seqLen * headDim];
        var c = new float[hh];
        var n = new float[headDim];
        var dC = new float[hh];
        var dN = new float[headDim];
        var dKS = new float[headDim];
        var dCp = new float[hh];
        var dNp = new float[headDim];
        var etraj = new float[seqLen];

        for (int b = 0; b < batch; b++)
            for (int h = 0; h < numHeads; h++)
            {
                int hOff = h * headDim;

                Array.Clear(c, 0, hh); Array.Clear(n, 0, headDim);
                float stab = 0.0f;
                for (int t = 0; t < seqLen; t++)
                {
                    Array.Copy(c, 0, ctraj, t * hh, hh);
                    Array.Copy(n, 0, ntraj, t * headDim, headDim);
                    etraj[t] = stab;
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gOff = (b * seqLen + t) * numHeads + h;
                    float iv = iGate[gOff]; if (iv > XLstmIGateClamp) iv = XLstmIGateClamp;
                    float f = fGate[gOff];
                    stab = MathF.Max(f * stab, iv); // exp(m_t) of the official stabilized form
                    for (int di = 0; di < headDim; di++)
                    {
                        n[di] = f * n[di] + iv * (k[baseOff + di] * kappa);
                        float vv = v[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            c[srow + ki] = f * c[srow + ki] + iv * vv * (k[baseOff + ki] * kappa);
                    }
                }

                Array.Clear(dC, 0, hh); Array.Clear(dN, 0, headDim);
                float gE = 0.0f;
                for (int t = seqLen - 1; t >= 0; t--)
                {
                    int baseOff = (b * seqLen + t) * modelDim + hOff;
                    int gOff = (b * seqLen + t) * numHeads + h;
                    float iv = iGate[gOff]; bool iClamped = iv > XLstmIGateClamp; if (iClamped) iv = XLstmIGateClamp;
                    float f = fGate[gOff], o = oGate[gOff];
                    int cpOff = t * hh, npOff = t * headDim;

                    float nq = 0.0f;
                    for (int di = 0; di < headDim; di++)
                    {
                        float nCur = f * ntraj[npOff + di] + iv * (k[baseOff + di] * kappa);
                        n[di] = nCur;
                        nq += nCur * q[baseOff + di];
                    }
                    for (int di = 0; di < headDim; di++)
                    {
                        float vv = v[baseOff + di];
                        int srow = di * headDim;
                        for (int ki = 0; ki < headDim; ki++)
                            c[srow + ki] = f * ctraj[cpOff + srow + ki] + iv * vv * (k[baseOff + ki] * kappa);
                    }
                    float absnq = MathF.Abs(nq);
                    float nf = absnq < 1.0f ? 1.0f : absnq;
                    float ePrev = etraj[t];
                    nf += XLstmNormalizerEpsilon * MathF.Max(f * ePrev, iv);
                    float dNfSign = absnq > 1.0f ? (nq > 0 ? 1.0f : -1.0f) : 0.0f;

                    float dO_acc = 0.0f, dnf = 0.0f;
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        float dh = dOut[baseOff + di];
                        float num = 0.0f;
                        for (int ki = 0; ki < headDim; ki++) num += c[srow + ki] * q[baseOff + ki];
                        dO_acc += dh * num / nf;
                        float dNum = dh * o / nf;
                        dnf += dh * o * num * (-1.0f / (nf * nf));
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            dC[srow + ki] += dNum * q[baseOff + ki];
                            dQ[baseOff + ki] += dNum * c[srow + ki];
                        }
                    }
                    dO[gOff] += dO_acc;

                    float dnq = dnf * dNfSign;
                    for (int j = 0; j < headDim; j++)
                    {
                        dN[j] += dnq * q[baseOff + j];
                        dQ[baseOff + j] += dnq * n[j];
                    }

                    Array.Clear(dKS, 0, headDim);
                    float dF_acc = 0.0f, dI_acc = 0.0f;
                    float gE_t = gE + XLstmNormalizerEpsilon * dnf; // d(loss)/d(exp(m_t)) through the eps * exp(m_t) normalizer term
                    if (f * ePrev >= iv) { dF_acc += gE_t * ePrev; gE = gE_t * f; } else { dI_acc += gE_t; gE = 0.0f; }
                    for (int di = 0; di < headDim; di++)
                    {
                        int srow = di * headDim;
                        float vv = v[baseOff + di];
                        float dVacc = 0.0f;
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            float dCt = dC[srow + ki];
                            float kSki = k[baseOff + ki] * kappa;
                            dF_acc += dCt * ctraj[cpOff + srow + ki];
                            dCp[srow + ki] = dCt * f;
                            dI_acc += dCt * vv * kSki;
                            dVacc += dCt * iv * kSki;
                            dKS[ki] += dCt * iv * vv;
                        }
                        dV[baseOff + di] += dVacc;
                    }
                    for (int di = 0; di < headDim; di++)
                    {
                        float dNt = dN[di];
                        dF_acc += dNt * ntraj[npOff + di];
                        dNp[di] = dNt * f;
                        dI_acc += dNt * (k[baseOff + di] * kappa);
                        dKS[di] += dNt * iv;
                    }
                    for (int j = 0; j < headDim; j++) dK[baseOff + j] += dKS[j] * kappa;

                    dI[gOff] += iClamped ? 0.0f : dI_acc;
                    dF[gOff] += dF_acc;

                    Array.Copy(dCp, 0, dC, 0, hh);
                    Array.Copy(dNp, 0, dN, 0, headDim);
                }
            }
    }
}
