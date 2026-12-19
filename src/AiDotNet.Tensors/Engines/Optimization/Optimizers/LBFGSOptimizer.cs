using System;
using System.Collections.Generic;

namespace AiDotNet.Tensors.Engines.Optimization.Optimizers;

/// <summary>
/// Limited-memory BFGS optimizer (Nocedal &amp; Wright, Numerical Optimization §7.2).
///
/// Closure-based: each call to <see cref="Step"/> repeatedly evaluates the user-supplied
/// loss + gradient closure while taking quasi-Newton steps along the L-BFGS direction
/// from the two-loop recursion. Optional strong-Wolfe line search. Maintains a history
/// of size <c>HistorySize</c> of (s, y) pairs flattened over all parameter buffers.
///
/// Layout matches PyTorch <c>torch.optim.LBFGS</c>:
///   * single parameter group only
///   * lr, max_iter, max_eval, tolerance_grad, tolerance_change, history_size
///   * line_search_fn ∈ { null, "strong_wolfe" }
///   * step(closure) returns the final loss
/// </summary>
public sealed class LBFGSOptimizer
{
    /// <summary>
    /// Shape of every parameter buffer the optimizer owns. The closure must write gradients
    /// of identical length back into the matching index of <see cref="GradientBuffers"/>.
    /// </summary>
    public IReadOnlyList<float[]> ParameterBuffers { get; }

    /// <summary>Gradient buffers in 1-1 correspondence with <see cref="ParameterBuffers"/>.</summary>
    public IReadOnlyList<float[]> GradientBuffers { get; }

    /// <summary>Step length. Defaults to 1.0 (PyTorch default).</summary>
    public float LearningRate { get; set; }

    /// <summary>Max inner iterations per <see cref="Step"/> call. Default 20.</summary>
    public int MaxIter { get; set; }

    /// <summary>Max function/gradient evaluations per <see cref="Step"/> call. Default 1.25 × <see cref="MaxIter"/>.</summary>
    public int MaxEval { get; set; }

    /// <summary>Termination if <c>max|g|</c> ≤ this value. Default 1e-7.</summary>
    public float ToleranceGrad { get; set; }

    /// <summary>Termination if <c>|step·d|</c> ≤ this value. Default 1e-9.</summary>
    public float ToleranceChange { get; set; }

    /// <summary>Number of (s, y) pairs to keep. Default 100.</summary>
    public int HistorySize { get; set; }

    /// <summary>Line-search strategy. <c>null</c> = constant step <see cref="LearningRate"/>; <c>"strong_wolfe"</c> = strong-Wolfe.</summary>
    public string? LineSearchFn { get; set; }

    private readonly int _flatLen;

    // History buffers; each holds up to HistorySize flattened parameter-sized vectors.
    // Using List<T> avoids per-iteration Queue.ToArray() copies in TwoLoopRecursion
    // and lets evicted vectors be recycled on subsequent iterations.
    private readonly List<float[]> _oldS = new List<float[]>();
    private readonly List<float[]> _oldY = new List<float[]>();
    private readonly List<float> _oldRho = new List<float>();
    private float _h0 = 1f; // diagonal Hessian estimate

    private float[]? _prevFlatGrad;
    private float[]? _scratchGrad;
    private float[]? _scratchGradNew;
    private float[]? _scratchGradPrev;
    private float[]? _scratchDir;
    private float[]? _scratchXInit;
    private float[]? _scratchQ;
    private float[]? _scratchR;
    private float[]? _scratchY;
    private float[]? _scratchS;
    private float[]? _scratchAlpha;

    /// <summary>Total number of <see cref="Step"/> calls made.</summary>
    public int StepCount { get; private set; }

    /// <summary>Total number of closure evaluations across all <see cref="Step"/> calls.</summary>
    public int FuncEvals { get; private set; }

    /// <summary>
    /// Build an LBFGS optimizer. Parameters and gradients are referenced (not copied);
    /// the caller is responsible for keeping them alive and for writing gradients into
    /// <see cref="GradientBuffers"/> from the closure.
    /// </summary>
    public LBFGSOptimizer(
        IReadOnlyList<float[]> parameterBuffers,
        IReadOnlyList<float[]> gradientBuffers,
        float lr = 1f,
        int maxIter = 20,
        int? maxEval = null,
        float toleranceGrad = 1e-7f,
        float toleranceChange = 1e-9f,
        int historySize = 100,
        string? lineSearchFn = null)
    {
        if (parameterBuffers == null) throw new ArgumentNullException(nameof(parameterBuffers));
        if (gradientBuffers == null) throw new ArgumentNullException(nameof(gradientBuffers));
        if (parameterBuffers.Count != gradientBuffers.Count)
            throw new ArgumentException("parameter and gradient buffers must have the same count.");
        for (int i = 0; i < parameterBuffers.Count; i++)
        {
            if (parameterBuffers[i].Length != gradientBuffers[i].Length)
                throw new ArgumentException($"parameter[{i}] length != gradient[{i}] length.");
        }
        if (lr <= 0f) throw new ArgumentOutOfRangeException(nameof(lr));
        if (maxIter <= 0) throw new ArgumentOutOfRangeException(nameof(maxIter));
        if (toleranceGrad < 0f) throw new ArgumentOutOfRangeException(nameof(toleranceGrad));
        if (toleranceChange < 0f) throw new ArgumentOutOfRangeException(nameof(toleranceChange));
        if (historySize <= 0) throw new ArgumentOutOfRangeException(nameof(historySize));
        if (lineSearchFn != null && lineSearchFn != "strong_wolfe")
            throw new ArgumentException($"unsupported line search '{lineSearchFn}'.", nameof(lineSearchFn));

        ParameterBuffers = parameterBuffers;
        GradientBuffers = gradientBuffers;
        LearningRate = lr;
        MaxIter = maxIter;
        MaxEval = maxEval ?? (int)(maxIter * 1.25);
        ToleranceGrad = toleranceGrad;
        ToleranceChange = toleranceChange;
        HistorySize = historySize;
        LineSearchFn = lineSearchFn;

        int flat = 0;
        for (int i = 0; i < parameterBuffers.Count; i++) flat += parameterBuffers[i].Length;
        _flatLen = flat;
    }

    /// <summary>
    /// Run up to <see cref="MaxIter"/> L-BFGS iterations. The closure must:
    /// 1) zero the gradient buffers (or allow this loop to do so),
    /// 2) compute the current loss, and
    /// 3) write ∇loss into <see cref="GradientBuffers"/>.
    /// Returns the final loss value.
    /// </summary>
    public float Step(Func<float> closure)
    {
        if (closure == null) throw new ArgumentNullException(nameof(closure));

        StepCount++;
        // Per-PyTorch semantics, MaxEval is a budget for THIS Step() call, not cumulative.
        // Stash the snapshot on the instance so StrongWolfe/Zoom helpers can also honor it.
        int funcEvalsAtStepStart = FuncEvals;
        _funcEvalsAtStepStart = funcEvalsAtStepStart;
        float loss = closure();
        FuncEvals++;
        float[] flatGrad = _scratchGrad ??= new float[_flatLen];
        FlattenGradientInto(flatGrad);
        float gMax = MaxAbs(flatGrad);
        if (gMax <= ToleranceGrad) return loss;

        float[] d = _scratchDir ??= new float[_flatLen]; // search direction (negative two-loop result)
        float[] xInit = _scratchXInit ??= new float[_flatLen];
        float[] gradNew = _scratchGradNew ??= new float[_flatLen];
        int nIter = 0;
        float t = LearningRate;
        // Treat the iteration as a fresh start whenever EITHER prev-grad or prev-direction
        // is missing.
        bool firstIter = _prevFlatGrad == null || _prevD == null;

        while (nIter < MaxIter)
        {
            nIter++;

            // ---------------- direction = − H · grad (two-loop recursion) ----------------
            if (firstIter)
            {
                Negate(flatGrad, d);
                _h0 = 1f;
            }
            else
            {
                float[] prevGrad = _prevFlatGrad ?? flatGrad;
                float[] prevD = _prevD ?? d;
                float[] y = _scratchY ??= new float[_flatLen];
                for (int j = 0; j < _flatLen; j++) y[j] = flatGrad[j] - prevGrad[j];
                float[] s = _scratchS ??= new float[_flatLen];
                for (int j = 0; j < _flatLen; j++) s[j] = prevD[j] * _prevT;
                float ys = Dot(y, s);
                if (ys > 1e-10f)
                {
                    float[] storedS;
                    float[] storedY;
                    if (_oldS.Count >= HistorySize)
                    {
                        storedS = _oldS[0];
                        storedY = _oldY[0];
                        _oldS.RemoveAt(0);
                        _oldY.RemoveAt(0);
                        _oldRho.RemoveAt(0);
                    }
                    else
                    {
                        storedS = new float[_flatLen];
                        storedY = new float[_flatLen];
                    }
                    Array.Copy(s, storedS, _flatLen);
                    Array.Copy(y, storedY, _flatLen);
                    _oldS.Add(storedS);
                    _oldY.Add(storedY);
                    _oldRho.Add(1f / ys);
                    _h0 = ys / Dot(y, y);
                }

                TwoLoopRecursion(flatGrad, d);
            }
            firstIter = false;

            // copy current grad into prev_grad for next step's y = g − g_prev
            if (_prevFlatGrad == null) _prevFlatGrad = new float[_flatLen];
            Array.Copy(flatGrad, _prevFlatGrad, _flatLen);
            float prevLoss = loss;

            // ---------------- step size selection ----------------
            float gtd = Dot(flatGrad, d);
            if (gtd > -ToleranceChange) break; // direction is not a descent direction

            // Reset t on the first inner step to lr; afterwards use 1.0 (matches PyTorch).
            t = nIter == 1 ? Math.Min(1f, 1f / Math.Max(1f, AbsSum(flatGrad))) * LearningRate : 1f;

            FlattenParamsInto(xInit);

            float lossNew;
            float tApplied;
            if (LineSearchFn == "strong_wolfe")
            {
                (lossNew, tApplied) = StrongWolfe(xInit, t, d, loss, flatGrad, gtd, closure, gradNew);
            }
            else
            {
                SetParamsFrom(xInit, d, t);
                lossNew = closure();
                FuncEvals++;
                FlattenGradientInto(gradNew);
                tApplied = t;
            }

            // Save what step we actually took, for the next iteration's s reconstruction.
            if (_prevD == null) _prevD = new float[_flatLen];
            Array.Copy(d, _prevD, _flatLen);
            _prevT = tApplied;
            t = tApplied;

            float dAbsMax = MaxAbs(d);
            if (Math.Abs(t) * dAbsMax <= ToleranceChange) { loss = lossNew; break; }
            if (Math.Abs(lossNew - prevLoss) < ToleranceChange) { loss = lossNew; break; }

            loss = lossNew;
            // Swap flatGrad and gradNew references (zero copy).
            (flatGrad, gradNew) = (gradNew, flatGrad);
            _scratchGrad = flatGrad;
            _scratchGradNew = gradNew;
            gMax = MaxAbs(flatGrad);
            if (gMax <= ToleranceGrad) break;
            if (FuncEvals - funcEvalsAtStepStart >= MaxEval) break;
        }

        return loss;
    }

    /// <summary>Reset L-BFGS history (forget the curvature pairs).</summary>
    public void Reset()
    {
        _oldS.Clear(); _oldY.Clear(); _oldRho.Clear();
        _prevFlatGrad = null;
        _prevD = null;
        _prevT = 0f;
        _h0 = 1f;
    }

    private float[]? _prevD;
    private float _prevT;

    // Set at the top of each Step() so the line-search helpers can short-circuit when
    // the per-call MaxEval budget is exhausted, instead of consuming arbitrary additional
    // closure evaluations and only honoring the budget after the line search returns.
    private int _funcEvalsAtStepStart;
    private bool BudgetExhausted => FuncEvals - _funcEvalsAtStepStart >= MaxEval;

    private void TwoLoopRecursion(float[] grad, float[] d)
    {
        // Two-loop recursion (Nocedal & Wright Algorithm 7.4):
        //   q ← g
        //   for i = m-1..0:  α_i = ρ_i s_iᵀ q;   q ← q − α_i y_i
        //   r ← H₀ q
        //   for i = 0..m-1:  β = ρ_i y_iᵀ r;     r ← r + s_i (α_i − β)
        //   direction = −r
        float[] q = _scratchQ ??= new float[_flatLen];
        Array.Copy(grad, q, _flatLen);
        int m = _oldS.Count;
        if (_scratchAlpha == null || _scratchAlpha.Length < m)
            _scratchAlpha = new float[Math.Max(m, HistorySize)];
        float[] alpha = _scratchAlpha;
        for (int i = m - 1; i >= 0; i--)
        {
            float ai = _oldRho[i] * Dot(_oldS[i], q);
            alpha[i] = ai;
            float[] yi = _oldY[i];
            for (int j = 0; j < _flatLen; j++) q[j] -= ai * yi[j];
        }
        float[] r = _scratchR ??= new float[_flatLen];
        for (int j = 0; j < _flatLen; j++) r[j] = _h0 * q[j];
        for (int i = 0; i < m; i++)
        {
            float beta = _oldRho[i] * Dot(_oldY[i], r);
            float diff = alpha[i] - beta;
            float[] si = _oldS[i];
            for (int j = 0; j < _flatLen; j++) r[j] += si[j] * diff;
        }
        for (int j = 0; j < _flatLen; j++) d[j] = -r[j];
    }

    private (float lossNew, float t) StrongWolfe(
        float[] xInit, float t, float[] d, float fInit, float[] gInit, float gtd, Func<float> closure, float[] gNew)
    {
        // Compact strong-Wolfe (Nocedal & Wright Algorithm 3.5/3.6).
        const float c1 = 1e-4f;
        const float c2 = 0.9f;
        const float xtol = 1e-9f;
        const int maxLs = 25;

        // Probe φ(t)
        SetParamsFrom(xInit, d, t);
        float fNew = closure(); FuncEvals++;
        FlattenGradientInto(gNew);
        float gtdNew = Dot(gNew, d);

        float tPrev = 0f, fPrev = fInit, gtdPrev = gtd;
        float[] gPrev = _scratchGradPrev ??= new float[_flatLen];
        bool hasGPrev = false;
        bool done = false;
        int ls = 0;
        while (!done && ls < maxLs && !BudgetExhausted)
        {
            ls++;
            if (fNew > fInit + c1 * t * gtd || (ls > 1 && fNew >= fPrev))
            {
                (fNew, t) = Zoom(xInit, d, fInit, gtd, tPrev, t, fPrev, fNew, gtdPrev, gtdNew, c1, c2, xtol, closure, hasGPrev ? gPrev : null, gNew);
                done = true; break;
            }
            if (Math.Abs(gtdNew) <= -c2 * gtd) { done = true; break; }
            if (gtdNew >= 0f)
            {
                (fNew, t) = Zoom(xInit, d, fInit, gtd, t, tPrev, fNew, fPrev, gtdNew, gtdPrev, c1, c2, xtol, closure, gNew, gNew);
                done = true; break;
            }

            // expand t
            float tNew = Math.Min(t * 2.5f, t + 100f);
            tPrev = t; fPrev = fNew; gtdPrev = gtdNew;
            Array.Copy(gNew, gPrev, _flatLen);
            hasGPrev = true;
            t = tNew;
            SetParamsFrom(xInit, d, t);
            fNew = closure(); FuncEvals++;
            FlattenGradientInto(gNew);
            gtdNew = Dot(gNew, d);
        }
        return (fNew, t);
    }

    private (float, float) Zoom(
        float[] xInit, float[] d, float fInit, float gtd,
        float lo, float hi, float fLo, float fHi, float gtdLo, float gtdHi,
        float c1, float c2, float xtol, Func<float> closure,
        float[]? gLoOpt, float[] gOut)
    {
        float fNew = fLo; float t = lo;
        bool evaluated = false;
        for (int it = 0; it < 25; it++)
        {
            if (BudgetExhausted) break;
            t = 0.5f * (lo + hi);
            if (Math.Abs(hi - lo) < xtol) break;
            SetParamsFrom(xInit, d, t);
            fNew = closure(); FuncEvals++;
            FlattenGradientInto(gOut);
            evaluated = true;
            float gtdNew = Dot(gOut, d);
            if (fNew > fInit + c1 * t * gtd || fNew >= fLo)
            {
                hi = t; fHi = fNew; gtdHi = gtdNew;
            }
            else
            {
                if (Math.Abs(gtdNew) <= -c2 * gtd) break;
                if (gtdNew * (hi - lo) >= 0f) { hi = lo; fHi = fLo; gtdHi = gtdLo; }
                lo = t; fLo = fNew; gtdLo = gtdNew;
            }
        }
        if (!evaluated)
        {
            if (gLoOpt != null && !ReferenceEquals(gLoOpt, gOut))
                Array.Copy(gLoOpt, gOut, _flatLen);
            else if (gLoOpt == null)
                Array.Clear(gOut, 0, _flatLen);
        }
        return (fNew, t);
    }

    // ----------------- helpers (flat <-> per-buffer) -----------------

    private void FlattenGradientInto(float[] flat)
    {
        int off = 0;
        for (int i = 0; i < GradientBuffers.Count; i++)
        {
            var src = GradientBuffers[i];
            Array.Copy(src, 0, flat, off, src.Length);
            off += src.Length;
        }
    }

    private void FlattenParamsInto(float[] flat)
    {
        int off = 0;
        for (int i = 0; i < ParameterBuffers.Count; i++)
        {
            var src = ParameterBuffers[i];
            Array.Copy(src, 0, flat, off, src.Length);
            off += src.Length;
        }
    }

    private void CopyToParams(float[] flat)
    {
        int off = 0;
        for (int i = 0; i < ParameterBuffers.Count; i++)
        {
            var dst = ParameterBuffers[i];
            Array.Copy(flat, off, dst, 0, dst.Length);
            off += dst.Length;
        }
    }

    private static void AddScaled(float[] dst, float[] dir, float t)
    {
        for (int i = 0; i < dst.Length; i++) dst[i] += t * dir[i];
    }

    /// <summary>Write <c>params ← xInit + t · d</c> directly into <see cref="ParameterBuffers"/>
    /// without mutating <paramref name="xInit"/>. Used by the line-search probes so the
    /// starting point remains stable across multiple t evaluations.</summary>
    private void SetParamsFrom(float[] xInit, float[] d, float t)
    {
        int off = 0;
        for (int b = 0; b < ParameterBuffers.Count; b++)
        {
            var dst = ParameterBuffers[b];
            for (int i = 0; i < dst.Length; i++) dst[i] = xInit[off + i] + t * d[off + i];
            off += dst.Length;
        }
    }
    private static void Negate(float[] src, float[] dst)
    {
        for (int i = 0; i < src.Length; i++) dst[i] = -src[i];
    }
    private static float Dot(float[] a, float[] b)
    {
        double acc = 0;
        for (int i = 0; i < a.Length; i++) acc += (double)a[i] * b[i];
        return (float)acc;
    }
    private static float MaxAbs(float[] a)
    {
        float m = 0f;
        for (int i = 0; i < a.Length; i++) { var x = Math.Abs(a[i]); if (x > m) m = x; }
        return m;
    }
    private static float AbsSum(float[] a)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i++) s += Math.Abs(a[i]);
        return (float)s;
    }
    private static float[] Abs(float[] a)
    {
        var r = new float[a.Length];
        for (int i = 0; i < a.Length; i++) r[i] = Math.Abs(a[i]);
        return r;
    }
    private static float[] ScaleCopy(float[] a, float t)
    {
        var r = new float[a.Length];
        for (int i = 0; i < a.Length; i++) r[i] = a[i] * t;
        return r;
    }
}
