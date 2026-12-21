using System;
using System.Buffers;
using AiDotNet.Tensors.Distributions.Constraints;

namespace AiDotNet.Tensors.Distributions.Transforms;

/// <summary>
/// Masked Autoregressive Flow (MAF) transform (Papamakarios et al., 2017).
///
/// True autoregressive flow: μ_i and s_i are computed at evaluation time from the
/// already-known prefix x_{1:i-1} via a user-supplied <see cref="Conditioner"/>
/// callback, so the same transform handles arbitrary inputs (not just the one its
/// parameters happened to be precomputed from).
///
/// Forward (analytic, parallel across event dim):
///   y_i = (x_i − μ_i(x_{1:i-1})) · exp(−s_i(x_{1:i-1}))
/// Inverse (sequential — the cost MAF accepts to make log_prob fast):
///   x_i = y_i · exp(s_i(x_{1:i-1})) + μ_i(x_{1:i-1})
/// log|det J| = −Σ s_i.
/// </summary>
public sealed class MaskedAutoregressiveFlowTransform : ITransform
{
    /// <summary>Conditioner: given the dim index <c>i</c> and the already-known prefix
    /// <c>x_{0..i-1}</c> (length <c>i</c>), returns <c>(μ_i, s_i)</c>. Same callback is
    /// invoked during forward, inverse, and log|det J| evaluation so the autoregressive
    /// contract holds for arbitrary inputs.</summary>
    public Func<int, float[], (float Mu, float LogScale)> Conditioner { get; }
    /// <summary>Event dimension D.</summary>
    public int D { get; }

    /// <summary>Build a MAF transform with a per-dim conditioner.</summary>
    public MaskedAutoregressiveFlowTransform(int d, Func<int, float[], (float Mu, float LogScale)> conditioner)
    {
        if (d <= 0) throw new ArgumentOutOfRangeException(nameof(d));
        Conditioner = conditioner ?? throw new ArgumentNullException(nameof(conditioner));
        D = d;
    }
    // Prefix buffers are reused across the batch when their total size is modest. Above the
    // cap (or for an empty batch) each call gets a transient slice, so a large D does not pin
    // D*(D-1)/2 floats per evaluation.
    private const long MaxCachedPrefixFloats = 1L << 20;

    private static float[][]? PrefixSlices(int d, int batch)
    {
        if (batch <= 0 || (long)d * (d - 1) / 2 > MaxCachedPrefixFloats) return null;
        var slices = new float[d][];
        slices[0] = Array.Empty<float>();
        for (int i = 1; i < d; i++) slices[i] = new float[i];
        return slices;
    }

    /// <inheritdoc />
    public IConstraint Domain => RealConstraint.Instance;
    /// <inheritdoc />
    public IConstraint Codomain => RealConstraint.Instance;
    /// <inheritdoc />
    public bool ConstantJacobian => false;
    /// <inheritdoc />
    public bool IsDimensionPreserving => true;

    /// <inheritdoc />
    public float[] Forward(float[] x)
    {
        if (x == null) throw new ArgumentNullException(nameof(x));
        if (x.Length % D != 0) throw new ArgumentException($"x.Length must be a multiple of D={D}.");
        int batch = x.Length / D;
        var y = new float[x.Length];
        var slices = PrefixSlices(D, batch);
        for (int b = 0; b < batch; b++)
        {
            int off = b * D;
            for (int i = 0; i < D; i++)
            {
                var slice = slices?[i] ?? (i == 0 ? Array.Empty<float>() : new float[i]);
                if (i > 0) Array.Copy(x, off, slice, 0, i);
                var (mu, s) = Conditioner(i, slice);
                y[off + i] = (x[off + i] - mu) * MathF.Exp(-s);
            }
        }
        return y;
    }
    /// <inheritdoc />
    public float[] Inverse(float[] y)
    {
        if (y == null) throw new ArgumentNullException(nameof(y));
        if (y.Length % D != 0) throw new ArgumentException($"y.Length must be a multiple of D={D}.");
        int batch = y.Length / D;
        var x = new float[y.Length];
        var slices = PrefixSlices(D, batch);
        for (int b = 0; b < batch; b++)
        {
            int off = b * D;
            for (int i = 0; i < D; i++)
            {
                var slice = slices?[i] ?? (i == 0 ? Array.Empty<float>() : new float[i]);
                if (i > 0) Array.Copy(x, off, slice, 0, i);
                var (mu, s) = Conditioner(i, slice);
                x[off + i] = y[off + i] * MathF.Exp(s) + mu;
            }
        }
        return x;
    }
    /// <inheritdoc />
    public float[] LogAbsDetJacobian(float[] x, float[] y)
    {
        if (x == null) throw new ArgumentNullException(nameof(x));
        if (x.Length % D != 0) throw new ArgumentException();
        var ldj = new float[x.Length];
        int batch = x.Length / D;
        var slices = PrefixSlices(D, batch);
        float invD = 1f / D;
        for (int b = 0; b < batch; b++)
        {
            int off = b * D;
            float per = 0f;
            for (int i = 0; i < D; i++)
            {
                var slice = slices?[i] ?? (i == 0 ? Array.Empty<float>() : new float[i]);
                if (i > 0) Array.Copy(x, off, slice, 0, i);
                var (_, s) = Conditioner(i, slice);
                per -= s;
            }
            float share = per * invD;
            for (int i = 0; i < D; i++) ldj[off + i] = share;
        }
        return ldj;
    }
}

/// <summary>
/// Neural Spline Flow (NSF) transform (Durkan et al., 2019), rational-quadratic spline variant.
/// Maps each event dim through a monotonic rational-quadratic spline parameterised by K knot
/// positions / heights / derivatives. Inputs outside <c>[Lower, Upper]</c> pass through
/// unchanged (linear tails at the boundary slopes).
/// </summary>
public sealed class NeuralSplineFlowTransform : ITransform
{
    /// <summary>Lower bound of the spline support.</summary>
    public float Lower { get; }
    /// <summary>Upper bound of the spline support.</summary>
    public float Upper { get; }
    /// <summary>Number of bins K (must be ≥ 1).</summary>
    public int Bins { get; }
    /// <summary>Per-batch knot widths Δx_k (length BatchSize·K, sums to Upper - Lower per batch).</summary>
    public float[] Widths { get; }
    /// <summary>Per-batch knot heights Δy_k (length BatchSize·K, sums to Upper - Lower per batch).</summary>
    public float[] Heights { get; }
    /// <summary>Per-batch knot derivatives d_k at internal knots (length BatchSize·(K+1), positive).</summary>
    public float[] Derivatives { get; }
    /// <summary>Event dimension (per-element spline; the same parameters are applied independently to each entry).</summary>
    public int D { get; }

    /// <summary>Build an NSF rational-quadratic spline transform.</summary>
    public NeuralSplineFlowTransform(
        float lower, float upper, int bins,
        float[] widths, float[] heights, float[] derivatives, int d)
    {
        if (widths == null) throw new ArgumentNullException(nameof(widths));
        if (heights == null) throw new ArgumentNullException(nameof(heights));
        if (derivatives == null) throw new ArgumentNullException(nameof(derivatives));
        if (d <= 0) throw new ArgumentOutOfRangeException(nameof(d), "d > 0.");
        if (upper <= lower) throw new ArgumentException("upper must be > lower.");
        if (bins < 1) throw new ArgumentException("bins >= 1.");
        if (widths.Length != heights.Length) throw new ArgumentException("widths and heights must be the same length.");
        if (widths.Length % bins != 0) throw new ArgumentException("widths.Length must be a multiple of bins.");
        int batch = widths.Length / bins;
        if (derivatives.Length != batch * (bins + 1))
            throw new ArgumentException(
                $"derivatives.Length ({derivatives.Length}) must equal batch · (bins + 1) = {batch * (bins + 1)}.");
        // Defensive copies + per-batch validation: knot widths/heights must be positive
        // and sum to (upper - lower) per batch row, otherwise the spline overshoots/
        // undershoots its support and inverse fails.
        float span = upper - lower;
        for (int b = 0; b < batch; b++)
        {
            float wSum = 0f, hSum = 0f;
            for (int k = 0; k < bins; k++)
            {
                float wk = widths[b * bins + k];
                float hk = heights[b * bins + k];
                if (!(wk > 0f)) throw new ArgumentException($"widths[{b},{k}] must be > 0.", nameof(widths));
                if (!(hk > 0f)) throw new ArgumentException($"heights[{b},{k}] must be > 0.", nameof(heights));
                wSum += wk; hSum += hk;
            }
            if (MathF.Abs(wSum - span) > 1e-3f * span)
                throw new ArgumentException(
                    $"widths row {b} sums to {wSum} but should equal upper-lower = {span}.", nameof(widths));
            if (MathF.Abs(hSum - span) > 1e-3f * span)
                throw new ArgumentException(
                    $"heights row {b} sums to {hSum} but should equal upper-lower = {span}.", nameof(heights));
        }
        for (int i = 0; i < derivatives.Length; i++)
            if (!(derivatives[i] > 0f)) throw new ArgumentException("derivatives > 0.");
        Lower = lower; Upper = upper; Bins = bins; D = d;
        Widths = (float[])widths.Clone();
        Heights = (float[])heights.Clone();
        Derivatives = (float[])derivatives.Clone();
        _paramBatch = batch;
    }
    private readonly int _paramBatch;

    // Knot positions are rebuilt from the current Widths/Heights on every call (O(batch·K),
    // below the cost of the call itself): those arrays are public and mutable, so knots cached
    // in the constructor would go stale when a caller updates them in place.
    private void BuildKnots(out float[] xKnots, out float[] yKnots)
    {
        int bins = Bins, stride = bins + 1;
        xKnots = new float[_paramBatch * stride];
        yKnots = new float[_paramBatch * stride];
        for (int b = 0; b < _paramBatch; b++)
        {
            float xc = Lower, yc = Lower;
            int kOff = b * stride;
            xKnots[kOff] = Lower;
            yKnots[kOff] = Lower;
            for (int k = 0; k < bins; k++)
            {
                xc += Widths[b * bins + k];
                yc += Heights[b * bins + k];
                xKnots[kOff + k + 1] = xc;
                yKnots[kOff + k + 1] = yc;
            }
        }
    }
    /// <inheritdoc />
    public IConstraint Domain => RealConstraint.Instance;
    /// <inheritdoc />
    public IConstraint Codomain => RealConstraint.Instance;
    /// <inheritdoc />
    public bool ConstantJacobian => false;
    /// <inheritdoc />
    public bool IsDimensionPreserving => true;

    /// <summary>
    /// Validate input length and resolve the per-element spline batch index. Caller-supplied
    /// arrays are flat <c>[N · D]</c> where <c>N</c> is the number of batches the parameter
    /// arrays were sized for (<c>Widths.Length / Bins</c>); other input lengths are rejected
    /// rather than silently wrapped via modulo, which previously hid a shape-mismatch.
    /// </summary>
    private void ValidateLength(int totalLength, string argName)
    {
        int expectedLen = _paramBatch * D;
        if (totalLength != expectedLen)
            throw new ArgumentException(
                $"{argName}.Length ({totalLength}) must equal paramBatch · D = {expectedLen} " +
                $"(paramBatch={_paramBatch} from Widths/Bins, D={D}). Modulo wrapping is rejected.",
                argName);
    }

    /// <inheritdoc />
    public float[] Forward(float[] x)
    {
        if (x == null) throw new ArgumentNullException(nameof(x));
        ValidateLength(x.Length, nameof(x));
        var y = new float[x.Length];
        int dim = D;
        BuildKnots(out var xk, out var yk);
        for (int b = 0; b < _paramBatch; b++)
        {
            int off = b * dim;
            for (int d = 0; d < dim; d++)
                y[off + d] = ApplySpline(x[off + d], b, forward: true, xk, yk, out _);
        }
        return y;
    }
    /// <inheritdoc />
    public float[] Inverse(float[] y)
    {
        if (y == null) throw new ArgumentNullException(nameof(y));
        ValidateLength(y.Length, nameof(y));
        var x = new float[y.Length];
        int dim = D;
        BuildKnots(out var xk, out var yk);
        for (int b = 0; b < _paramBatch; b++)
        {
            int off = b * dim;
            for (int d = 0; d < dim; d++)
                x[off + d] = ApplySpline(y[off + d], b, forward: false, xk, yk, out _);
        }
        return x;
    }
    /// <inheritdoc />
    public float[] LogAbsDetJacobian(float[] x, float[] y)
    {
        if (x == null) throw new ArgumentNullException(nameof(x));
        ValidateLength(x.Length, nameof(x));
        var ldj = new float[x.Length];
        int dim = D;
        BuildKnots(out var xk, out var yk);
        for (int b = 0; b < _paramBatch; b++)
        {
            int off = b * dim;
            for (int d = 0; d < dim; d++)
            {
                ApplySpline(x[off + d], b, forward: true, xk, yk, out float dlog);
                ldj[off + d] = dlog;
            }
        }
        return ldj;
    }

    private float ApplySpline(float input, int batchIdx, bool forward, float[] xKnots, float[] yKnots, out float logDeriv)
    {
        // Linear identity outside [Lower, Upper].
        if (input < Lower || input > Upper) { logDeriv = 0f; return input; }

        int stride = Bins + 1;
        int kOff = batchIdx * stride;
        var knots = forward ? xKnots : yKnots;
        int lo = 0, hi = Bins - 1;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (input > knots[kOff + mid + 1]) lo = mid + 1;
            else hi = mid;
        }
        int bin = lo;
        // Row sums may fall short of the span by the constructor's tolerance, so an input
        // inside [Lower, Upper] can still lie past the last knot: treat it as outside.
        if (input > knots[kOff + bin + 1]) { logDeriv = 0f; return input; }
        float xCum = xKnots[kOff + bin];
        float yCum = yKnots[kOff + bin];
        float xWidth = Widths[batchIdx * Bins + bin];
        float yHeight = Heights[batchIdx * Bins + bin];

        float dk  = Derivatives[batchIdx * (Bins + 1) + bin];
        float dk1 = Derivatives[batchIdx * (Bins + 1) + bin + 1];
        float s = yHeight / xWidth;

        if (forward)
        {
            float xi = (input - xCum) / xWidth;
            float numer = yHeight * (s * xi * xi + dk * xi * (1f - xi));
            float denom = s + (dk + dk1 - 2f * s) * xi * (1f - xi);
            float y = yCum + numer / denom;
            // Derivative for log_abs_det:
            float t = (s * s) * (dk1 * xi * xi + 2f * s * xi * (1f - xi) + dk * (1f - xi) * (1f - xi));
            logDeriv = MathF.Log(t) - 2f * MathF.Log(denom);
            return y;
        }
        else
        {
            // Inverse via solving the quadratic numer/denom = (y − yCum)/yHeight for xi.
            float yRel = (input - yCum) / yHeight;
            float a = yHeight * (s - dk) + (input - yCum) * (dk + dk1 - 2f * s);
            float b = yHeight * dk - (input - yCum) * (dk + dk1 - 2f * s);
            float c = -s * (input - yCum);
            float disc = b * b - 4f * a * c;
            if (disc < 0) disc = 0;
            float xi = 2f * c / (-b - MathF.Sqrt(disc));
            float x = xCum + xi * xWidth;
            float t = (s * s) * (dk1 * xi * xi + 2f * s * xi * (1f - xi) + dk * (1f - xi) * (1f - xi));
            float denom = s + (dk + dk1 - 2f * s) * xi * (1f - xi);
            logDeriv = -(MathF.Log(t) - 2f * MathF.Log(denom));
            _ = yRel;
            return x;
        }
    }
}
