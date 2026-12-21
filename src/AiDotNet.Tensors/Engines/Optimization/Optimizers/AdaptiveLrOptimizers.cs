using System;
using System.Collections.Generic;

namespace AiDotNet.Tensors.Engines.Optimization.Optimizers;

/// <summary>
/// D-Adapt-Adam (Defazio &amp; Mishchenko, 2023) — Adam variant that estimates the
/// optimal step size online. The user supplies an upper-bound learning rate
/// (default 1.0) and the optimizer adapts a scalar <c>d_t</c> upward across training,
/// so no manual LR schedule is required.
///
/// Algorithm (per the paper, single-d / Adam variant):
///   m_t = β₁·m + (1-β₁)·d·g
///   v_t = β₂·v + (1-β₂)·(d·g)²
///   s_t = β₂·s + (1-β₂)·d·g
///   numerator   += d·⟨g, s⟩
///   denominator  = β₂·denominator + (1-β₂)·‖s‖₁
///   d_hat = numerator / denominator
///   d_{t+1} = max(d, d_hat / d_coef)        // d only ever grows
///   p ← p − lr·d_{t+1}·m / (sqrt(v) + eps·d_{t+1})
/// </summary>
public sealed class DAdaptAdamOptimizer : OptimizerBase
{
    /// <inheritdoc />
    internal override bool HasGroupStatistics => true;

    private static readonly Dictionary<string, double> _defaults = new Dictionary<string, double>
    {
        ["lr"] = 1.0, ["beta1"] = 0.9, ["beta2"] = 0.999, ["eps"] = 1e-8,
        ["weight_decay"] = 0.0, ["d0"] = 1e-6, ["growth_rate"] = double.PositiveInfinity,
    };
    private static readonly string[] _stateNames = new[] { "step" };
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, double> Defaults => _defaults;
    /// <inheritdoc />
    protected override IReadOnlyList<string> StateNames => _stateNames;

    /// <summary>The current adapted scalar <c>d</c> (one per param group).</summary>
    public double[] CurrentD { get; private set; } = Array.Empty<double>();

    private readonly double[] _groupSums = new double[2];

    /// <inheritdoc />
    protected override Dictionary<string, OptimizerStateValue> GetGroupExtraState(int groupIndex)
    {
        var dict = new Dictionary<string, OptimizerStateValue>();
        if (groupIndex < CurrentD.Length)
            dict["current_d"] = OptimizerStateValue.FromFloat((float)CurrentD[groupIndex]);
        return dict;
    }

    /// <inheritdoc />
    protected override void SetGroupExtraState(int groupIndex, Dictionary<string, OptimizerStateValue> extraState)
    {
        if (CurrentD.Length <= groupIndex)
        {
            var grown = new double[groupIndex + 1];
            Array.Copy(CurrentD, grown, CurrentD.Length);
            for (int i = CurrentD.Length; i < grown.Length; i++)
                grown[i] = ParamGroups[i].GetOption("d0", 1e-6);
            CurrentD = grown;
        }
        if (extraState.TryGetValue("current_d", out var d) && d.FloatValue.HasValue)
            CurrentD[groupIndex] = d.FloatValue.Value;
    }

    /// <inheritdoc />
    public override void Step()
    {
        BeginStep();
        try {
        // Grow the per-group d-array incrementally — adding a new param group mid-training
        // must not wipe the adapted d_t values that already exist for prior groups.
        if (CurrentD.Length < ParamGroups.Count)
        {
            int oldLen = CurrentD.Length;
            var grown = new double[ParamGroups.Count];
            Array.Copy(CurrentD, grown, oldLen);
            for (int i = oldLen; i < grown.Length; i++) grown[i] = ParamGroups[i].GetOption("d0", 1e-6);
            CurrentD = grown;
        }

        for (int gi = 0; gi < ParamGroups.Count; gi++)
        {
            var g = ParamGroups[gi];
            float lr = (float)g.LearningRate;
            float b1 = (float)g.GetOption("beta1", 0.9);
            float b2 = (float)g.GetOption("beta2", 0.999);
            float eps = (float)g.GetOption("eps", 1e-8);
            float wd = (float)g.GetOption("weight_decay", 0.0);
            double d = CurrentD[gi];

            // Group-wide accumulators for the d-update.
            double sk_l1 = 0;
            double numerator = 0;

            for (int pi = 0; pi < g.Parameters.Count; pi++)
            {
                if (!ShouldStep(gi, pi) || StepOnDevice(gi, pi)) continue;
                float[] p = HostParameter(gi, pi);
                var slot = GetOrCreateState(gi, pi, p.Length);
                if (!slot.ContainsKey("exp_avg"))     slot["exp_avg"]     = OptimizerStateValue.FromTensor(new float[p.Length]);
                if (!slot.ContainsKey("exp_avg_sq"))  slot["exp_avg_sq"]  = OptimizerStateValue.FromTensor(new float[p.Length]);
                if (!slot.ContainsKey("s"))           slot["s"]           = OptimizerStateValue.FromTensor(new float[p.Length]);

                int step = (slot["step"].IntValue ?? 0) + 1;
                slot["step"].IntValue = step;
                var m = slot["exp_avg"].Tensor!;
                var v = slot["exp_avg_sq"].Tensor!;
                var s = slot["s"].Tensor!;

                // True sparse path: (m, v, s, p) updates at touched indices only.
                // The d-update accumulators (sk_l1, numerator) skip the b2 decay of s
                // at untouched indices — accepted approximation. s[i] for rarely-touched
                // rows stays at its last value rather than decaying, slightly biasing
                // the d adaptation toward keeping d larger. In practice the d-update is
                // dominated by the active rows; rare-row contributions are second order.
                if (TryGetSparseGradient(gi, pi, out var sIdx, out var sVal, out var sNnz))
                {
                    if (sNnz != 0)
                    {
                        for (int k = 0; k < sNnz; k++)
                        {
                            int i = sIdx[k];
                            float gRaw = sVal[k];
                            if (wd != 0f) gRaw += wd * p[i];
                            double dg2 = d * gRaw;
                            double dgSq2 = dg2 * dg2;
                            m[i] = (float)(b1 * m[i] + (1.0 - b1) * dg2);
                            v[i] = (float)(b2 * v[i] + (1.0 - b2) * dgSq2);
                            s[i] = (float)(b2 * s[i] + (1.0 - b2) * (lr * dg2));
                            sk_l1 += Math.Abs(s[i]);
                            numerator += lr * dg2 * s[i];
                            float denom = (float)(MathF.Sqrt(v[i]) + eps * d);
                            p[i] -= lr * m[i] / denom;
                        }
                    }
                    continue;
                }

                var grad = DenseGradient(gi, pi, p, wd).Span;

                double oneMinusB1 = 1.0 - b1;
                double oneMinusB2 = 1.0 - b2;
                double epsD = eps * d;
                for (int i = 0; i < p.Length; i++)
                {
                    double dg = d * grad[i];
                    double dgSq = dg * dg;
                    float mi = (float)(b1 * m[i] + oneMinusB1 * dg);
                    float vi = (float)(b2 * v[i] + oneMinusB2 * dgSq);
                    // s acts as a running 'gradient times d' L1 sum signal
                    float si = (float)(b2 * s[i] + oneMinusB2 * (lr * dg));
                    m[i] = mi;
                    v[i] = vi;
                    s[i] = si;
                    sk_l1 += Math.Abs(si);
                    numerator += lr * dg * si;
                    float denom = (float)(MathF.Sqrt(vi) + epsD);
                    p[i] -= lr * mi / denom;
                }
            }

            // d update — only ever grows. growth_rate caps how fast d can rise per step.
            // Sharded (ZeRO): the d-update reads sums over the whole group, so combine every rank's share.
            _groupSums[0] = sk_l1;
            _groupSums[1] = numerator;
            ReduceGroupStatistics(_groupSums);
            sk_l1 = _groupSums[0];
            numerator = _groupSums[1];
            if (sk_l1 > 0)
            {
                double dHat = numerator / ((1.0 - b2) * sk_l1);
                double growthCap = g.GetOption("growth_rate", double.PositiveInfinity);
                if (growthCap < 1.0 || double.IsNaN(growthCap))
                    throw new InvalidOperationException(
                        $"growth_rate must be ≥ 1.0 (d can only grow); got {growthCap}.");
                double newD = Math.Min(Math.Max(d, dHat), d * growthCap);
                CurrentD[gi] = newD;
            }
        }
        } finally { EndStep(); }
    }
}

/// <summary>
/// Prodigy (Mishchenko &amp; Defazio, 2024) — improved D-Adaptation that adapts <c>d</c>
/// faster by tracking a richer denominator (β₂-running of d·s rather than s alone)
/// and by incorporating a small bias-correction. Identical state surface to
/// <see cref="DAdaptAdamOptimizer"/>; the difference is in the d-update formula.
/// </summary>
public sealed class ProdigyOptimizer : OptimizerBase
{
    /// <inheritdoc />
    internal override bool HasGroupStatistics => true;

    private static readonly Dictionary<string, double> _defaults = new Dictionary<string, double>
    {
        ["lr"] = 1.0, ["beta1"] = 0.9, ["beta2"] = 0.999, ["eps"] = 1e-8,
        ["weight_decay"] = 0.0, ["d0"] = 1e-6,
        ["beta3"] = 0.0,  // 0 disables β3 EMA; >0 uses √β2 variant from the paper
        ["growth_rate"] = double.PositiveInfinity,
    };
    private static readonly string[] _stateNames = new[] { "step" };
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, double> Defaults => _defaults;
    /// <inheritdoc />
    protected override IReadOnlyList<string> StateNames => _stateNames;

    /// <summary>Current adapted scalar d (one per param group).</summary>
    public double[] CurrentD { get; private set; } = Array.Empty<double>();

    /// <summary>Numerator EMA used for the d-update (one per group).</summary>
    public double[] DNumerator { get; private set; } = Array.Empty<double>();

    private readonly double[] _groupSums = new double[2];

    /// <inheritdoc />
    protected override Dictionary<string, OptimizerStateValue> GetGroupExtraState(int groupIndex)
    {
        var dict = new Dictionary<string, OptimizerStateValue>();
        if (groupIndex < CurrentD.Length)
        {
            dict["current_d"]    = OptimizerStateValue.FromFloat((float)CurrentD[groupIndex]);
            dict["d_numerator"]  = OptimizerStateValue.FromFloat((float)DNumerator[groupIndex]);
        }
        return dict;
    }

    /// <inheritdoc />
    protected override void SetGroupExtraState(int groupIndex, Dictionary<string, OptimizerStateValue> extraState)
    {
        if (CurrentD.Length <= groupIndex)
        {
            int newLen = groupIndex + 1;
            var grownD = new double[newLen];
            var grownN = new double[newLen];
            Array.Copy(CurrentD,   grownD, CurrentD.Length);
            Array.Copy(DNumerator, grownN, DNumerator.Length);
            for (int i = CurrentD.Length; i < grownD.Length; i++)
                grownD[i] = ParamGroups[i].GetOption("d0", 1e-6);
            CurrentD = grownD;
            DNumerator = grownN;
        }
        if (extraState.TryGetValue("current_d", out var d) && d.FloatValue.HasValue)
            CurrentD[groupIndex] = d.FloatValue.Value;
        if (extraState.TryGetValue("d_numerator", out var n) && n.FloatValue.HasValue)
            DNumerator[groupIndex] = n.FloatValue.Value;
    }

    /// <inheritdoc />
    public override void Step()
    {
        BeginStep();
        try {
        // Grow CurrentD / DNumerator incrementally so groups added mid-training keep their
        // adapted state instead of being silently reset on the next Step().
        if (CurrentD.Length < ParamGroups.Count)
        {
            int oldLen = CurrentD.Length;
            var grownD = new double[ParamGroups.Count];
            var grownN = new double[ParamGroups.Count];
            Array.Copy(CurrentD,   grownD, oldLen);
            Array.Copy(DNumerator, grownN, oldLen);
            for (int i = oldLen; i < grownD.Length; i++) grownD[i] = ParamGroups[i].GetOption("d0", 1e-6);
            CurrentD = grownD;
            DNumerator = grownN;
        }

        for (int gi = 0; gi < ParamGroups.Count; gi++)
        {
            var g = ParamGroups[gi];
            float lr = (float)g.LearningRate;
            float b1 = (float)g.GetOption("beta1", 0.9);
            float b2 = (float)g.GetOption("beta2", 0.999);
            float eps = (float)g.GetOption("eps", 1e-8);
            float wd = (float)g.GetOption("weight_decay", 0.0);
            double d = CurrentD[gi];
            // Prodigy-specific: beta3 — when 0, paper recommends sqrt(beta2).
            double b3 = g.GetOption("beta3", 0.0);
            if (b3 == 0.0) b3 = Math.Sqrt(b2);

            // Per-step delta to apply to the running numerator/denominator.
            double dDelta = 0;
            double sk_l1 = 0;

            for (int pi = 0; pi < g.Parameters.Count; pi++)
            {
                if (!ShouldStep(gi, pi) || StepOnDevice(gi, pi)) continue;
                float[] p = HostParameter(gi, pi);
                var slot = GetOrCreateState(gi, pi, p.Length);
                if (!slot.ContainsKey("exp_avg"))     slot["exp_avg"]     = OptimizerStateValue.FromTensor(new float[p.Length]);
                if (!slot.ContainsKey("exp_avg_sq"))  slot["exp_avg_sq"]  = OptimizerStateValue.FromTensor(new float[p.Length]);
                if (!slot.ContainsKey("s"))           slot["s"]           = OptimizerStateValue.FromTensor(new float[p.Length]);
                if (!slot.ContainsKey("p0"))
                {
                    // Snapshot the initial parameters; the d-update uses ⟨p_t − p_0, g_t⟩.
                    var p0 = new float[p.Length];
                    Array.Copy(p, p0, p.Length);
                    slot["p0"] = OptimizerStateValue.FromTensor(p0);
                }

                int step = (slot["step"].IntValue ?? 0) + 1;
                slot["step"].IntValue = step;
                var m = slot["exp_avg"].Tensor!;
                var v = slot["exp_avg_sq"].Tensor!;
                var s = slot["s"].Tensor!;
                var p0v = slot["p0"].Tensor!;

                // True sparse path: (m, v, s, p) updates at touched indices only.
                // Same approximation as D-Adapt: s[i] for untouched indices skips the
                // b3 decay. Accepted trade for embedding-table workloads.
                if (TryGetSparseGradient(gi, pi, out var sIdx, out var sVal, out var sNnz))
                {
                    if (sNnz != 0)
                    {
                        for (int k = 0; k < sNnz; k++)
                        {
                            int i = sIdx[k];
                            float gRaw = sVal[k];
                            if (wd != 0f) gRaw += wd * p[i];
                            double dg2 = d * gRaw;
                            m[i] = (float)(b1 * m[i] + (1.0 - b1) * dg2);
                            v[i] = (float)(b2 * v[i] + (1.0 - b2) * dg2 * dg2);
                            s[i] = (float)(b3 * s[i] + (1.0 - b3) * lr * dg2);
                            sk_l1 += Math.Abs(s[i]);
                            dDelta += d * dg2 * (p0v[i] - p[i]);
                            float denom = (float)(MathF.Sqrt(v[i]) + eps * d);
                            p[i] -= lr * m[i] / denom;
                        }
                    }
                    continue;
                }

                var grad = DenseGradient(gi, pi, p, wd).Span;

                double oneMinusB1 = 1.0 - b1;
                double oneMinusB2 = 1.0 - b2;
                double oneMinusB3 = 1.0 - b3;
                double epsD = eps * d;
                for (int i = 0; i < p.Length; i++)
                {
                    double dg = d * grad[i];
                    float mi = (float)(b1 * m[i] + oneMinusB1 * dg);
                    float vi = (float)(b2 * v[i] + oneMinusB2 * dg * dg);
                    float si = (float)(b3 * s[i] + oneMinusB3 * lr * dg);
                    m[i] = mi;
                    v[i] = vi;
                    s[i] = si;
                    sk_l1 += Math.Abs(si);
                    dDelta += d * dg * (p0v[i] - p[i]);
                    float denom = (float)(MathF.Sqrt(vi) + epsD);
                    p[i] -= lr * mi / denom;
                }
            }

            // Sharded (ZeRO): the d-update reads sums over the whole group, so combine every rank's share.
            _groupSums[0] = dDelta;
            _groupSums[1] = sk_l1;
            ReduceGroupStatistics(_groupSums);
            dDelta = _groupSums[0];
            sk_l1 = _groupSums[1];
            DNumerator[gi] = b3 * DNumerator[gi] + dDelta;
            if (sk_l1 > 0)
            {
                double dHat = DNumerator[gi] / ((1.0 - b3) * sk_l1);
                double growthCap = g.GetOption("growth_rate", double.PositiveInfinity);
                if (growthCap < 1.0 || double.IsNaN(growthCap))
                    throw new InvalidOperationException(
                        $"growth_rate must be ≥ 1.0 (d can only grow); got {growthCap}.");
                double newD = Math.Min(Math.Max(d, dHat), d * growthCap);
                CurrentD[gi] = newD;
            }
        }
        } finally { EndStep(); }
    }
}
