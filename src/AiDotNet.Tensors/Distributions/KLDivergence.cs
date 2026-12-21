using System;
using System.Buffers;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Distributions.Helpers;

namespace AiDotNet.Tensors.Distributions;

/// <summary>
/// Open registry of analytical KL-divergence formulas. Mirrors PyTorch's
/// <c>torch.distributions.kl.register_kl</c>: users can register new pairs at runtime
/// and the dispatch picks the most-specific formula. The library ships analytical
/// pairs for every common distribution combination (~10 by default); users can extend.
/// </summary>
public static class KLDivergence
{
    private static readonly ConcurrentDictionary<(Type p, Type q), Func<IDistribution, IDistribution, float[]>> _registry = new();

    static KLDivergence()
    {
        Register<NormalDistribution, NormalDistribution>(KlNormalNormal);
        Register<BernoulliDistribution, BernoulliDistribution>(KlBernoulliBernoulli);
        Register<CategoricalDistribution, CategoricalDistribution>(KlCategoricalCategorical);
        Register<UniformDistribution, UniformDistribution>(KlUniformUniform);
        Register<ExponentialDistribution, ExponentialDistribution>(KlExpExp);
        Register<LaplaceDistribution, LaplaceDistribution>(KlLaplaceLaplace);
        Register<GammaDistribution, GammaDistribution>(KlGammaGamma);
        Register<BetaDistribution, BetaDistribution>(KlBetaBeta);
        Register<DirichletDistribution, DirichletDistribution>(KlDirichletDirichlet);
        Register<DiagonalMultivariateNormalDistribution, DiagonalMultivariateNormalDistribution>(KlDiagMvnDiagMvn);
        Register<MultivariateNormalDistribution, MultivariateNormalDistribution>(KlMvnMvn);
    }

    /// <summary>Register an analytical KL-divergence formula for a (P, Q) type pair.</summary>
    public static void Register<TP, TQ>(Func<TP, TQ, float[]> fn)
        where TP : IDistribution
        where TQ : IDistribution
    {
        _registry[(typeof(TP), typeof(TQ))] = (p, q) => fn((TP)p, (TQ)q);
    }

    /// <summary>Remove a previously-registered (P, Q) handler. Returns true if a handler was
    /// removed. Tests that register custom handlers should call this in a <c>finally</c> block
    /// so their changes do not leak into other tests in a parallel collection.</summary>
    public static bool Unregister<TP, TQ>()
        where TP : IDistribution
        where TQ : IDistribution
        => _registry.TryRemove((typeof(TP), typeof(TQ)), out _);

    /// <summary>
    /// Compute KL(p || q) using a registered analytical formula if one exists, otherwise
    /// throw with a helpful message. (Monte-Carlo fallback is the user's responsibility:
    /// drawing N samples and computing <c>p.LogProb(x) - q.LogProb(x)</c>.)
    ///
    /// Lookup is polymorphic: if no exact-type entry exists, the registry is searched for
    /// the most-specific registered (P, Q) pair where <c>P.IsAssignableFrom(p)</c> and
    /// <c>Q.IsAssignableFrom(q)</c>. This matches PyTorch's <c>kl_divergence</c> dispatch
    /// and lets users register handlers against base classes / interfaces.
    /// </summary>
    public static float[] Compute(IDistribution p, IDistribution q)
    {
        if (p == null) throw new ArgumentNullException(nameof(p));
        if (q == null) throw new ArgumentNullException(nameof(q));
        var pt = p.GetType();
        var qt = q.GetType();
        if (_registry.TryGetValue((pt, qt), out var fn))
            return fn(p, q);

        // Polymorphic fallback: pick the most-specific (P, Q) entry whose types are
        // assignable from p / q. "Most specific" = sum of inheritance distances minimised.
        Func<IDistribution, IDistribution, float[]>? bestFn = null;
        int bestScore = int.MaxValue;
        foreach (var kv in _registry)
        {
            if (!kv.Key.p.IsAssignableFrom(pt) || !kv.Key.q.IsAssignableFrom(qt)) continue;
            int score = InheritanceDistance(pt, kv.Key.p) + InheritanceDistance(qt, kv.Key.q);
            if (score < bestScore) { bestScore = score; bestFn = kv.Value; }
        }
        if (bestFn != null) return bestFn(p, q);

        throw new NotSupportedException(
            $"No analytical KL divergence registered for ({p.GetType().Name}, {q.GetType().Name}). " +
            "Register one via KLDivergence.Register or use Monte-Carlo estimation.");
    }

    private static int InheritanceDistance(Type derived, Type baseType)
    {
        if (derived == baseType) return 0;
        int d = 0;
        var t = derived;
        while (t != null && t != baseType) { t = t.BaseType; d++; }
        if (t == baseType) return d;
        // Interface match — assign a fixed positive distance so concrete-type matches win.
        return baseType.IsInterface ? 1000 : int.MaxValue;
    }

    /// <summary>True iff an analytical formula is registered for the given type pair.</summary>
    public static bool IsRegistered<TP, TQ>() where TP : IDistribution where TQ : IDistribution =>
        _registry.ContainsKey((typeof(TP), typeof(TQ)));

    // -------- Built-in analytical formulas --------

    private static float[] KlNormalNormal(NormalDistribution p, NormalDistribution q)
    {
        if (p.BatchSize != q.BatchSize) throw new ArgumentException("batch shapes must match.");
        var kl = new float[p.BatchSize];
        for (int i = 0; i < p.BatchSize; i++)
        {
            float diff = p.Loc[i] - q.Loc[i];
            float var1 = p.Scale[i] * p.Scale[i];
            float var2 = q.Scale[i] * q.Scale[i];
            kl[i] = MathF.Log(q.Scale[i] / p.Scale[i]) + (var1 + diff * diff) / (2f * var2) - 0.5f;
        }
        return kl;
    }

    private static float[] KlBernoulliBernoulli(BernoulliDistribution p, BernoulliDistribution q)
    {
        if (p.BatchSize != q.BatchSize) throw new ArgumentException();
        // ProbsRaw avoids the O(N) Clone() that the public Probs getter would do per access.
        var pProbs = p.ProbsRaw;
        var qProbs = q.ProbsRaw;
        var kl = new float[p.BatchSize];
        for (int i = 0; i < p.BatchSize; i++)
        {
            float pp = pProbs[i], qq = qProbs[i];
            float a = pp > 0f ? pp * (MathF.Log(pp) - MathF.Log(qq)) : 0f;
            float b = pp < 1f ? (1f - pp) * (MathF.Log(1f - pp) - MathF.Log(1f - qq)) : 0f;
            kl[i] = a + b;
        }
        return kl;
    }

    private static float[] KlCategoricalCategorical(CategoricalDistribution p, CategoricalDistribution q)
    {
        if (p.BatchSize != q.BatchSize || p.K != q.K) throw new ArgumentException();
        var pProbs = p.ProbsRaw;
        var qProbs = q.ProbsRaw;
        var kl = new float[p.BatchSize];
        for (int b = 0; b < p.BatchSize; b++)
        {
            float s = 0f;
            for (int k = 0; k < p.K; k++)
            {
                float pk = pProbs[b * p.K + k]; float qk = qProbs[b * q.K + k];
                if (pk > 0f && qk == 0f) { s = float.PositiveInfinity; break; }
                if (pk > 0f) s += pk * (MathF.Log(pk) - MathF.Log(qk));
            }
            kl[b] = s;
        }
        return kl;
    }

    private static float[] KlUniformUniform(UniformDistribution p, UniformDistribution q)
    {
        if (p.BatchSize != q.BatchSize) throw new ArgumentException();
        var kl = new float[p.BatchSize];
        for (int i = 0; i < p.BatchSize; i++)
        {
            // KL(U(a,b) || U(c,d)) = log((d-c)/(b-a)) if [a,b] ⊂ [c,d], else +∞.
            if (p.Low[i] >= q.Low[i] && p.High[i] <= q.High[i])
                kl[i] = MathF.Log((q.High[i] - q.Low[i]) / (p.High[i] - p.Low[i]));
            else
                kl[i] = float.PositiveInfinity;
        }
        return kl;
    }

    private static float[] KlExpExp(ExponentialDistribution p, ExponentialDistribution q)
    {
        if (p.BatchSize != q.BatchSize) throw new ArgumentException();
        var kl = new float[p.BatchSize];
        for (int i = 0; i < p.BatchSize; i++)
            kl[i] = MathF.Log(p.Rate[i] / q.Rate[i]) + q.Rate[i] / p.Rate[i] - 1f;
        return kl;
    }

    private static float[] KlLaplaceLaplace(LaplaceDistribution p, LaplaceDistribution q)
    {
        if (p.BatchSize != q.BatchSize) throw new ArgumentException();
        var kl = new float[p.BatchSize];
        for (int i = 0; i < p.BatchSize; i++)
        {
            float diff = MathF.Abs(p.Loc[i] - q.Loc[i]);
            kl[i] = MathF.Log(q.Scale[i] / p.Scale[i])
                  + (p.Scale[i] * MathF.Exp(-diff / p.Scale[i]) + diff) / q.Scale[i] - 1f;
        }
        return kl;
    }

    private static float[] KlGammaGamma(GammaDistribution p, GammaDistribution q)
    {
        if (p.BatchSize != q.BatchSize) throw new ArgumentException();
        var kl = new float[p.BatchSize];
        for (int i = 0; i < p.BatchSize; i++)
        {
            float ap = p.Concentration[i]; float aq = q.Concentration[i];
            float bp = p.Rate[i]; float bq = q.Rate[i];
            kl[i] = (ap - aq) * SpecialFunctions.Digamma(ap)
                  - SpecialFunctions.Lgamma(ap) + SpecialFunctions.Lgamma(aq)
                  + aq * (MathF.Log(bp) - MathF.Log(bq))
                  + ap * (bq - bp) / bp;
        }
        return kl;
    }

    private static float[] KlBetaBeta(BetaDistribution p, BetaDistribution q)
    {
        if (p.BatchSize != q.BatchSize) throw new ArgumentException();
        var kl = new float[p.BatchSize];
        for (int i = 0; i < p.BatchSize; i++)
        {
            float a1p = p.Concentration1[i]; float a0p = p.Concentration0[i];
            float a1q = q.Concentration1[i]; float a0q = q.Concentration0[i];
            float sumP = a1p + a0p; float sumQ = a1q + a0q;
            kl[i] = SpecialFunctions.LogBeta(a1q, a0q) - SpecialFunctions.LogBeta(a1p, a0p)
                  + (a1p - a1q) * SpecialFunctions.Digamma(a1p)
                  + (a0p - a0q) * SpecialFunctions.Digamma(a0p)
                  + (a1q - a1p + a0q - a0p) * SpecialFunctions.Digamma(sumP);
        }
        return kl;
    }

    private static float[] KlDirichletDirichlet(DirichletDistribution p, DirichletDistribution q)
    {
        if (p.BatchSize != q.BatchSize || p.K != q.K) throw new ArgumentException();
        int batch = p.BatchSize;
        int k = p.K;
        var pConc = p.Concentration;
        var qConc = q.Concentration;
        var kl = new float[batch];
        for (int b = 0; b < batch; b++)
        {
            int off = b * k;
            float a0p = 0f, a0q = 0f;
            for (int i = 0; i < k; i++)
            {
                a0p += pConc[off + i];
                a0q += qConc[off + i];
            }
            float digA0p = SpecialFunctions.Digamma(a0p);
            float term = SpecialFunctions.Lgamma(a0p) - SpecialFunctions.Lgamma(a0q);
            for (int i = 0; i < k; i++)
            {
                float ap = pConc[off + i];
                float aq = qConc[off + i];
                term += SpecialFunctions.Lgamma(aq) - SpecialFunctions.Lgamma(ap)
                      + (ap - aq) * (SpecialFunctions.Digamma(ap) - digA0p);
            }
            kl[b] = term;
        }
        return kl;
    }

    private static float[] KlDiagMvnDiagMvn(DiagonalMultivariateNormalDistribution p, DiagonalMultivariateNormalDistribution q)
    {
        if (p.BatchSize != q.BatchSize || p.D != q.D) throw new ArgumentException();
        var kl = new float[p.BatchSize];
        for (int b = 0; b < p.BatchSize; b++)
        {
            float trace = 0f, quad = 0f, halfLogRatio = 0f;
            for (int i = 0; i < p.D; i++)
            {
                float vp = p.Scale[b * p.D + i] * p.Scale[b * p.D + i];
                float vq = q.Scale[b * p.D + i] * q.Scale[b * p.D + i];
                float diff = p.Loc[b * p.D + i] - q.Loc[b * p.D + i];
                trace += vp / vq;
                quad  += diff * diff / vq;
                halfLogRatio += MathF.Log(q.Scale[b * p.D + i]) - MathF.Log(p.Scale[b * p.D + i]);
            }
            kl[b] = 0.5f * (trace + quad - p.D) + halfLogRatio;
        }
        return kl;
    }

    private static float[] KlMvnMvn(MultivariateNormalDistribution p, MultivariateNormalDistribution q)
    {
        if (p.BatchSize != q.BatchSize || p.D != q.D) throw new ArgumentException();
        int batch = p.BatchSize;
        int d = p.D;
        int d2 = d * d;
        var pLoc = p.Loc;
        var qLoc = q.Loc;
        var pChol = p.CholeskyL;
        var qChol = q.CholeskyL;
        var kl = new float[batch];
        var sol = ArrayPool<float>.Shared.Rent(d);
        try
        {
            for (int b = 0; b < batch; b++)
            {
                int vecOff = b * d;
                int matOff = b * d2;
                // KL = 0.5 · ( tr(Σ_q⁻¹ Σ_p) + (μ_q − μ_p)ᵀ Σ_q⁻¹ (μ_q − μ_p) − D + log(|Σ_q| / |Σ_p|) )
                float halfLogP = 0f, halfLogQ = 0f;
                for (int i = 0; i < d; i++)
                {
                    int diagIdx = matOff + i * d + i;
                    halfLogP += MathF.Log(pChol[diagIdx]);
                    halfLogQ += MathF.Log(qChol[diagIdx]);
                }
                // Forward-substitute L_q · sol = (μ_p - μ_q) directly without an extra diff array.
                float quad = 0f;
                for (int i = 0; i < d; i++)
                {
                    int rowOff = matOff + i * d;
                    float s = pLoc[vecOff + i] - qLoc[vecOff + i];
                    for (int j = 0; j < i; j++) s -= qChol[rowOff + j] * sol[j];
                    float si = s / qChol[rowOff + i];
                    sol[i] = si;
                    quad += si * si;
                }
                // tr(Σ_q⁻¹ Σ_p): solve L_q · Y = L_p column-by-column; since L_p is lower-triangular,
                // Y[0..j-1, j] == 0 identically, so start rows and inner sums at j.
                float trace = 0f;
                for (int j = 0; j < d; j++)
                {
                    for (int i = j; i < d; i++)
                    {
                        int rowOff = matOff + i * d;
                        float s = pChol[rowOff + j];
                        for (int k = j; k < i; k++) s -= qChol[rowOff + k] * sol[k];
                        float si = s / qChol[rowOff + i];
                        sol[i] = si;
                        trace += si * si;
                    }
                }
                kl[b] = 0.5f * (trace + quad - d) + halfLogQ - halfLogP;
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(sol);
        }
        return kl;
    }
}
