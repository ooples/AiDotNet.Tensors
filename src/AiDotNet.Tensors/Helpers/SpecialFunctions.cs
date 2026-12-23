using System;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Double-precision special functions behind the torch.special parity ops. Each uses a method that reaches close to
/// double precision without coefficient tables: series where they converge without cancellation, asymptotic
/// expansions far out, continued fractions, and the trapezoid rule on integral representations whose integrands are
/// periodic or decay doubly-exponentially (where it converges exponentially fast).
/// </summary>
internal static class SpecialFunctions
{
    private const double SqrtPi = 1.7724538509055160273;
    private const double TwoOverSqrtPi = 2.0 / SqrtPi;
    private const double Sqrt2 = 1.4142135623730950488;
    private const double EulerGamma = 0.57721566490153286061;
    private static readonly double ErfcAt2_5 = ErfcLarge(2.5);

    // ---- error function family -------------------------------------------------------------------------------

    /// <summary>erf(x).</summary>
    public static double Erf(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        if (double.IsInfinity(x)) return x > 0 ? 1.0 : -1.0;
        if (Math.Abs(x) < 0.5) return ErfSeries(x);
        // erf = 1 - erfc with erfc ≤ 0.48 here, so the subtraction cannot cancel.
        double tail = Erfc(Math.Abs(x));
        return x > 0 ? 1.0 - tail : tail - 1.0;
    }

    /// <summary>erfc(x) = 1 - erf(x), without cancellation for large x.</summary>
    public static double Erfc(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        if (double.IsInfinity(x)) return x > 0 ? 0.0 : 2.0;
        if (x >= 2.5) return ErfcLarge(x);
        if (x >= 0.5) return ErfcMid(x);
        if (x <= -0.5) return 2.0 - Erfc(-x);
        return 1.0 - ErfSeries(x);
    }

    // erfc on [0.5, 2.5): erfc(2.5) plus (2/√π)∫ₓ^{2.5} e^{-t²} dt. Both terms are positive, so unlike 1 - erf(x)
    // nothing cancels as erfc(x) gets small (1 - erf lost ~3 digits by x ≈ 2.5); 32-node Gauss–Legendre on an
    // interval of length ≤ 2 integrates the Gaussian to double precision.
    private static double ErfcMid(double x)
    {
        var (nodes, weights) = GaussLegendreRule(32);
        double mid = 0.5 * (x + 2.5);
        double half = 0.5 * (2.5 - x);
        double sum = 0.0;
        for (int i = 0; i < nodes.Length; i++)
        {
            double t = mid + half * nodes[i];
            sum += weights[i] * Math.Exp(-t * t);
        }
        return ErfcAt2_5 + TwoOverSqrtPi * (half * sum);
    }

    /// <summary>The scaled complementary error function erfcx(x) = exp(x²)·erfc(x).</summary>
    public static double Erfcx(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        if (double.IsPositiveInfinity(x)) return 0.0;
        if (x >= 2.5) return ErfcContinuedFraction(x) / SqrtPi;
        if (x >= 0.5) return Math.Exp(x * x) * ErfcMid(x);
        if (x > -0.5) return Math.Exp(x * x) * (1.0 - ErfSeries(x));
        if (x < -26.7) return double.PositiveInfinity;
        return 2.0 * Math.Exp(x * x) - Erfcx(-x);
    }

    // erf(x) = 2/√π Σ (-1)^n x^(2n+1) / (n! (2n+1)), used for |x| < 2.5 (terms stay below ~e^6.25).
    private static double ErfSeries(double x)
    {
        double x2 = x * x, term = x, sum = x;
        for (int n = 1; n < 200; n++)
        {
            term *= -x2 / n;
            double add = term / (2 * n + 1);
            sum += add;
            if (Math.Abs(add) < 1e-17 * Math.Abs(sum)) break;
        }
        return 2.0 / SqrtPi * sum;
    }

    private static double ErfcLarge(double x) => Math.Exp(-x * x) * ErfcContinuedFraction(x) / SqrtPi;

    // √π·exp(x²)·erfc(x) = 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + 2/(x + ...))))), modified Lentz, x ≥ 2.5.
    private static double ErfcContinuedFraction(double x)
    {
        const double Tiny = 1e-300;
        double f = x, c = x, d = 0;
        for (int n = 1; n < 500; n++)
        {
            double a = n / 2.0;
            d = x + a * d;
            d = Math.Abs(d) < Tiny ? Tiny : d;
            c = x + a / c;
            c = Math.Abs(c) < Tiny ? Tiny : c;
            d = 1.0 / d;
            double delta = c * d;
            f *= delta;
            if (Math.Abs(delta - 1.0) < 1e-16) break;
        }
        return 1.0 / f;
    }

    /// <summary>The standard normal CDF Φ(x).</summary>
    public static double Ndtr(double x) => 0.5 * Erfc(-x / Sqrt2);

    /// <summary>log Φ(x), accurate in the far left tail.</summary>
    public static double LogNdtr(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        if (double.IsNegativeInfinity(x)) return double.NegativeInfinity;
        // log(1 - Φ(-x)) without forming 1 - Φ(-x), which keeps only ~|log10 Φ(-x)| digits of the small deviation.
        if (x > 0) return Log1p(-Ndtr(-x));
        if (x > -1.0) return Math.Log(Ndtr(x));
        // Φ(x) = ½·erfcx(-x/√2)·exp(-x²/2)
        return Math.Log(0.5 * Erfcx(-x / Sqrt2)) - 0.5 * x * x;
    }

    /// <summary>log(1 + y), accurate for small y (Goldberg's correction; .NET Framework has no Math.Log1P).</summary>
    public static double Log1p(double y)
    {
        double u = 1.0 + y;
        return u == 1.0 ? y : Math.Log(u) * y / (u - 1.0);
    }

    /// <summary>sin(πx) with exact argument reduction: exactly 0 at every integer, including huge ones.</summary>
    public static double SinPi(double x)
    {
        if (double.IsNaN(x) || double.IsInfinity(x)) return double.NaN;
        double r = x - 2.0 * Math.Round(x / 2.0);   // exact: r ∈ [-1, 1], sin(πx) = sin(πr)
        double a = Math.Abs(r);
        if (a == 0.0 || a == 1.0) return 0.0;
        if (a > 0.5) a = 1.0 - a;                    // sin(π(1 - a)) = sin(πa)
        return Math.Sign(r) * Math.Sin(Math.PI * a);
    }

    /// <summary>cos(πx) with exact argument reduction: exactly 0 at every half-integer.</summary>
    public static double CosPi(double x)
    {
        if (double.IsNaN(x) || double.IsInfinity(x)) return double.NaN;
        double a = Math.Abs(x - 2.0 * Math.Round(x / 2.0));   // cos(πx) = cos(πa), a ∈ [0, 1]
        if (a == 0.5) return 0.0;
        return a > 0.5 ? -Math.Sin(Math.PI * (a - 0.5)) : Math.Sin(Math.PI * (0.5 - a));
    }

    /// <summary>The standard normal quantile Φ⁻¹(p) by Wichura's algorithm AS 241 (PPND16, relative error about 1e-16).</summary>
    public static double Ndtri(double p)
    {
        if (double.IsNaN(p) || p < 0 || p > 1) return double.NaN;
        double q = p - 0.5;
        return NormalQuantile(q, q < 0 ? p : 1.0 - p);
    }

    /// <summary>
    /// The inverse error function: erf⁻¹(x) = Φ⁻¹((1 + x) / 2) / √2. The distance from the median is x / 2, so
    /// small arguments keep all their digits instead of losing them in 1 + x. NaN outside [-1, 1].
    /// </summary>
    public static double ErfInv(double x)
    {
        if (double.IsNaN(x) || x < -1 || x > 1) return double.NaN;
        // The cubic term is below rounding error here. Halving a subnormal first can lose its last bit.
        if (Math.Abs(x) < 1e-9) return x * (SqrtPi / 2);
        return NormalQuantile(0.5 * x, 0.5 * (1.0 - Math.Abs(x))) / Sqrt2;
    }

    /// <summary>AS 241: the quantile at distance <paramref name="q"/> from the median, where <paramref name="tail"/>
    /// is the probability of the nearer tail.</summary>
    private static double NormalQuantile(double q, double tail)
    {
        if (Math.Abs(q) <= 0.425)
        {
            double r = 0.180625 - q * q;
            return q * (((((((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r
                        + 45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r
                        + 133.14166789178437745) * r + 3.387132872796366608)
                / (((((((5226.495278852545925 * r + 28729.085735721942674) * r + 39307.89580009271061) * r
                        + 21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r
                        + 42.313330701600911252) * r + 1.0);
        }

        if (tail <= 0) return q < 0 ? double.NegativeInfinity : double.PositiveInfinity;
        double s = Math.Sqrt(-Math.Log(tail));
        double value;
        if (s <= 5.0)
        {
            s -= 1.6;
            value = (((((((7.7454501427834140764e-4 * s + 0.0227238449892691845833) * s + 0.24178072517745061177) * s
                        + 1.27045825245236838258) * s + 3.64784832476320460504) * s + 5.7694972214606914055) * s
                        + 4.6303378461565452959) * s + 1.42343711074968357734)
                / (((((((1.05075007164441684324e-9 * s + 5.475938084995344946e-4) * s + 0.0151986665636164571966) * s
                        + 0.14810397642748007459) * s + 0.68976733498510000455) * s + 1.6763848301838038494) * s
                        + 2.05319162663775882187) * s + 1.0);
        }
        else
        {
            s -= 5.0;
            value = (((((((2.01033439929228813265e-7 * s + 2.71155556874348757815e-5) * s + 0.0012426609473880784386) * s
                        + 0.026532189526576123093) * s + 0.29656057182850489123) * s + 1.7848265399172913358) * s
                        + 5.4637849111641143699) * s + 6.6579046435011037772)
                / (((((((2.04426310338993978564e-15 * s + 1.4215117583164458887e-7) * s + 1.8463183175100546818e-5) * s
                        + 7.868691311456132591e-4) * s + 0.0148753612908506148525) * s + 0.13692988092273580531) * s
                        + 0.59983220655588793769) * s + 1.0);
        }
        return q < 0 ? -value : value;
    }

    // ---- gamma family ------------------------------------------------------------------------------------------

    private static readonly double[] Lanczos =
    {
        0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
        -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
    };

    /// <summary>log|Γ(x)| (Lanczos, g = 7, with reflection below ½).</summary>
    public static double LogGamma(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        if (double.IsInfinity(x)) return double.PositiveInfinity;
        if (x <= 0 && Math.Floor(x) == x) return double.PositiveInfinity;
        if (x < 0.5) return Math.Log(Math.PI / Math.Abs(Math.Sin(Math.PI * x))) - LogGamma(1 - x);
        x -= 1;
        double a = Lanczos[0], t = x + 7.5;
        for (int i = 1; i < 9; i++) a += Lanczos[i] / (x + i);
        return 0.5 * Math.Log(2 * Math.PI) + (x + 0.5) * Math.Log(t) - t + Math.Log(a);
    }

    /// <summary>ψ(x) = d/dx log Γ(x): recurrence up to x ≥ 6, then the asymptotic series.</summary>
    public static double Digamma(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        if (x <= 0 && Math.Floor(x) == x) return double.NaN;
        double result = 0;
        if (x < 0)
        {
            // ψ(1 - x) - ψ(x) = π·cot(πx)
            result -= Math.PI / Math.Tan(Math.PI * x);
            x = 1 - x;
        }
        while (x < 6) { result -= 1 / x; x += 1; }
        double f = 1 / (x * x);
        double series = f * (-1.0 / 12 + f * (1.0 / 120 + f * (-1.0 / 252 + f * (1.0 / 240 + f * (-1.0 / 132 + f * (691.0 / 32760 - f / 12))))));
        return result + Math.Log(x) - 0.5 / x + series;
    }

    /// <summary>The regularized lower incomplete gamma function P(a, x).</summary>
    public static double Igamma(double a, double x)
    {
        if (double.IsNaN(a) || double.IsNaN(x) || a <= 0 || x < 0) return double.NaN;
        if (x == 0) return 0;
        if (double.IsPositiveInfinity(x)) return 1;
        return x < a + 1 ? IgammaSeries(a, x) : 1.0 - IgammaContinuedFraction(a, x);
    }

    /// <summary>The regularized upper incomplete gamma function Q(a, x) = 1 - P(a, x).</summary>
    public static double Igammac(double a, double x)
    {
        if (double.IsNaN(a) || double.IsNaN(x) || a <= 0 || x < 0) return double.NaN;
        if (x == 0) return 1;
        if (double.IsPositiveInfinity(x)) return 0;
        return x < a + 1 ? 1.0 - IgammaSeries(a, x) : IgammaContinuedFraction(a, x);
    }

    private static double IgammaSeries(double a, double x)
    {
        double ap = a, sum = 1.0 / a, del = sum;
        for (int n = 0; n < 1000; n++)
        {
            ap += 1;
            del *= x / ap;
            sum += del;
            if (Math.Abs(del) < Math.Abs(sum) * 1e-16) break;
        }
        return sum * Math.Exp(-x + a * Math.Log(x) - LogGamma(a));
    }

    private static double IgammaContinuedFraction(double a, double x)
    {
        const double Tiny = 1e-300;
        double b = x + 1 - a, c = 1 / Tiny, d = 1 / b, h = d;
        for (int i = 1; i < 1000; i++)
        {
            double an = -i * (i - a);
            b += 2;
            d = an * d + b;
            if (Math.Abs(d) < Tiny) d = Tiny;
            c = b + an / c;
            if (Math.Abs(c) < Tiny) c = Tiny;
            d = 1 / d;
            double del = d * c;
            h *= del;
            if (Math.Abs(del - 1) < 1e-16) break;
        }
        return Math.Exp(-x + a * Math.Log(x) - LogGamma(a)) * h;
    }

    /// <summary>The multivariate log-gamma function of dimension <paramref name="p"/>.</summary>
    public static double Mvlgamma(double x, int p)
    {
        double sum = p * (p - 1) / 4.0 * Math.Log(Math.PI);
        for (int j = 0; j < p; j++) sum += LogGamma(x - j / 2.0);
        return sum;
    }

    /// <summary>d/dx of <see cref="Mvlgamma"/>: Σⱼ ψ(x - j/2).</summary>
    public static double MvlgammaDerivative(double x, int p)
    {
        double sum = 0;
        for (int j = 0; j < p; j++) sum += Digamma(x - j / 2.0);
        return sum;
    }

    // ---- Bessel functions --------------------------------------------------------------------------------------

    // e^{-t} underflows to zero for t > 745, so integrands past it contribute nothing.
    private const double ExpUnderflow = 745;

    // Above this argument the scaled I and K use their large-x asymptotic series: the smallest term there is about
    // e^{-2x} (below 1e-43), and the quadratures below it would otherwise need O(√x) nodes (I) or alias (K).
    private const double LargeArgument = 50;

    // Σ (±1)ᵏ (x/2)^{2k+n} / (k!(k+n)!), the power series of J_n (alternating) or I_n; used for |x| < 2, where it
    // converges in a few terms with no cancellation and is exact at 0 (the quadratures leave ~1e-17 there).
    private static double BesselSeries(int n, double x, bool alternating)
    {
        double half = x / 2, term = 1;
        for (int k = 1; k <= n; k++) term *= half / k;
        double sum = term, q = half * half * (alternating ? -1 : 1);
        for (int k = 1; k < 60; k++)
        {
            term *= q / (k * (double)(k + n));
            sum += term;
            if (Math.Abs(term) <= 1e-17 * Math.Abs(sum)) break;
        }
        return sum;
    }

    // Σ_k c_k(μ)/xᵏ with c_k = c_{k-1}·(μ - (2k-1)²)/(8k), the large-x series shared by e^{-x}I (alternating) and
    // e^{x}K; summed to its smallest term.
    private static double ModifiedBesselAsymptotic(double mu, double x, bool alternating)
    {
        double term = 1, sum = 1, last = double.MaxValue;
        for (int k = 1; k < 200; k++)
        {
            term *= (mu - (2.0 * k - 1) * (2.0 * k - 1)) / (8.0 * k * x) * (alternating ? -1 : 1);
            if (Math.Abs(term) > last) break;
            last = Math.Abs(term);
            sum += term;
            if (Math.Abs(term) < 1e-17 * Math.Abs(sum)) break;
        }
        return sum;
    }

    // Hankel's asymptotic expansion for integer order n ≥ 0, x large: returns (J_n, Y_n).
    private static (double J, double Y) HankelAsymptotic(int n, double x)
    {
        double mu = 4.0 * n * n, p = 1, q = 0, term = 1;
        double lastP = double.MaxValue;
        for (int k = 1; k < 60; k++)
        {
            term *= (mu - (2 * k - 1) * (2 * k - 1)) / (k * 8.0 * x);
            if (Math.Abs(term) > lastP) break;   // the series is asymptotic: stop at its smallest term
            lastP = Math.Abs(term);
            if (k % 2 == 1) q += ((k / 2) % 2 == 0 ? 1 : -1) * term;
            else p += ((k / 2) % 2 == 0 ? 1 : -1) * term;
            if (Math.Abs(term) < 1e-17) break;
        }
        // cos/sin(x - φ) through cos x and sin x, reduced exactly (ExactTrig); forming x - φ first rounds it to x's ulp
        // (1.2e-10 at x = 1e6), an error the cosine then carries in full near its zeros.
        double phi = (n / 2.0 + 0.25) * Math.PI, s = Math.Sqrt(2 / (Math.PI * x));
        double cx = ExactTrig.Cos(x), sx = ExactTrig.Sin(x), cp = Math.Cos(phi), sp = Math.Sin(phi);
        double cosChi = cx * cp + sx * sp, sinChi = sx * cp - cx * sp;
        return (s * (p * cosChi - q * sinChi), s * (p * sinChi + q * cosChi));
    }

    /// <summary>The Bessel function of the first kind J_n(x), integer n.</summary>
    public static double BesselJ(int n, double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        double ax = Math.Abs(x);
        if (double.IsInfinity(ax)) return 0;
        if (ax < 2) return BesselSeries(n, x, alternating: true);
        if (ax > 25) return (n % 2 == 1 && x < 0 ? -1 : 1) * HankelAsymptotic(n, ax).J;
        // J_n(x) = (1/2π)∫₀^{2π} cos(nτ - x sin τ) dτ: a periodic analytic integrand, so the equally spaced mean
        // converges exponentially (aliasing error ~ J_N(x)).
        int points = 2 * (int)Math.Ceiling(ax) + 48;
        double sum = 0;
        for (int i = 0; i < points; i++)
        {
            double tau = 2 * Math.PI * i / points;
            sum += Math.Cos(n * tau - x * Math.Sin(tau));
        }
        return sum / points;
    }

    // DLMF 10.8.2 power series for Y_0(x) and Y_1(x) on 0 < x <= 2: converges in ~14 terms with no quadrature loop.
    private static double BesselYSmall(int n, double x)
    {
        double q = -0.25 * x * x;
        double logTerm = Math.Log(0.5 * x) + EulerGamma;
        if (n == 0)
        {
            double term = 1.0, jSum = 1.0, hSum = 0.0, harmonic = 0.0;
            for (int k = 1; k < 60; k++)
            {
                term *= q / ((double)k * k);
                harmonic += 1.0 / k;
                jSum += term;
                double hAdd = term * harmonic;
                hSum += hAdd;
                if (Math.Abs(term) <= 1e-17 * Math.Abs(jSum) && Math.Abs(hAdd) <= 1e-17 * Math.Abs(hSum))
                    break;
            }
            return (2.0 / Math.PI) * (logTerm * jSum - hSum);
        }

        double term1 = 1.0, jSeries = 1.0, hSum1 = 1.0, hPrev = 0.0, hNext = 1.0;
        for (int k = 1; k < 60; k++)
        {
            term1 *= q / ((double)k * (k + 1));
            hPrev = hNext;
            hNext += 1.0 / (k + 1);
            jSeries += term1;
            double hAdd = term1 * (hPrev + hNext);
            hSum1 += hAdd;
            if (Math.Abs(term1) <= 1e-17 * Math.Abs(jSeries) && Math.Abs(hAdd) <= 1e-17 * Math.Abs(hSum1))
                break;
        }
        double j1 = 0.5 * x * jSeries;
        return (-2.0 / x + 2.0 * logTerm * j1 - 0.5 * x * hSum1) / Math.PI;
    }

    // DLMF 10.31.2 power series for K_0(x) and K_1(x) on 0 < x <= 2: converges in ~14 terms with no quadrature loop.
    private static double BesselKSmall(int n, double x)
    {
        double p = 0.25 * x * x;
        double logTerm = Math.Log(0.5 * x) + EulerGamma;
        if (n == 0)
        {
            double term = 1.0, iSum = 1.0, hSum = 0.0, harmonic = 0.0;
            for (int k = 1; k < 60; k++)
            {
                term *= p / ((double)k * k);
                harmonic += 1.0 / k;
                iSum += term;
                double hAdd = term * harmonic;
                hSum += hAdd;
                if (term <= 1e-17 * iSum && hAdd <= 1e-17 * hSum)
                    break;
            }
            return -logTerm * iSum + hSum;
        }

        double term1 = 1.0, iSeries = 1.0, hSum1 = 1.0, hPrev = 0.0, hNext = 1.0;
        for (int k = 1; k < 60; k++)
        {
            term1 *= p / ((double)k * (k + 1));
            hPrev = hNext;
            hNext += 1.0 / (k + 1);
            iSeries += term1;
            double hAdd = term1 * (hPrev + hNext);
            hSum1 += hAdd;
            if (term1 <= 1e-17 * iSeries && hAdd <= 1e-17 * hSum1)
                break;
        }
        double i1 = 0.5 * x * iSeries;
        return 1.0 / x + logTerm * i1 - 0.25 * x * hSum1;
    }

    /// <summary>The Bessel function of the second kind Y_n(x), integer n, x &gt; 0.</summary>
    public static double BesselY(int n, double x)
    {
        if (double.IsNaN(x) || x < 0) return double.NaN;
        if (x == 0) return double.NegativeInfinity;
        if (double.IsPositiveInfinity(x)) return 0;
        if ((n == 0 || n == 1) && x <= 2.0) return BesselYSmall(n, x);
        if (x > 25) return HankelAsymptotic(n, x).Y;
        // Y_n(x) = (1/π)∫₀^π sin(x sin τ - nτ) dτ - (1/π)∫₀^∞ (e^{nt} + (-1)ⁿe^{-nt}) e^{-x sinh t} dt.
        double first = GaussLegendre(0, Math.PI, 96, tau => Math.Sin(x * Math.Sin(tau) - n * tau));
        double sign = n % 2 == 0 ? 1 : -1;
        // Not even in t, so the trapezoid rule would only be O(h²) here: composite Gauss–Legendre instead.
        double second = DecayingGaussLegendre(t => (Math.Exp(n * t) + sign * Math.Exp(-n * t)) * Math.Exp(-x * Math.Sinh(t)),
            t => x * Math.Sinh(t) - n * t > ExpUnderflow);
        return (first - second) / Math.PI;
    }

    /// <summary>
    /// The modified Bessel function of the first kind, exponentially scaled: e^{-|x|}·I_n(x), integer n.
    /// </summary>
    public static double BesselIScaled(int n, double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        double ax = Math.Abs(x);
        double sign = n % 2 == 1 && x < 0 ? -1 : 1;
        if (ax < 2) return sign * Math.Exp(-ax) * BesselSeries(n, ax, alternating: false);
        // e^{-x}I_n(x) ~ (2πx)^{-1/2} Σ (-1)ᵏ c_k(4n²)/xᵏ; 0 at infinity.
        if (ax > LargeArgument) return sign * ModifiedBesselAsymptotic(4.0 * n * n, ax, alternating: true) / Math.Sqrt(2 * Math.PI * ax);
        // I_n(x) = (1/2π)∫₀^{2π} e^{x cos τ} cos(nτ) dτ; scaled by e^{-|x|} so large x cannot overflow. Fourier
        // coefficients beyond k decay like e^{-k²/2|x|}, so √(80|x|) + 40 points reach double precision.
        int points = 40 + (int)Math.Ceiling(Math.Sqrt(80 * ax));
        double sum = 0;
        for (int i = 0; i < points; i++)
        {
            double tau = 2 * Math.PI * i / points;
            sum += Math.Exp(ax * (Math.Cos(tau) - 1)) * Math.Cos(n * tau);
        }
        return sign * sum / points;
    }

    /// <summary>The modified Bessel function of the first kind I_n(x), integer n.</summary>
    /// <remarks>
    /// The scaling e^{|x|} is applied as two factors of e^{|x|/2}: e^{|x|} alone overflows past |x| ≈ 709.78 while
    /// I_n(x) itself stays finite to about |x| ≈ 713.98 (I0(710) ≈ 3.35e306).
    /// </remarks>
    public static double BesselI(int n, double x)
    {
        if (double.IsInfinity(x)) return n % 2 == 1 && x < 0 ? double.NegativeInfinity : double.PositiveInfinity;
        double halfScale = Math.Exp(Math.Abs(x) / 2);
        return BesselIScaled(n, x) * halfScale * halfScale;
    }

    /// <summary>
    /// The modified Bessel function of the second kind, exponentially scaled: e^{x}·K_ν(x), x &gt; 0, any real ν.
    /// </summary>
    public static double BesselKScaled(double nu, double x)
    {
        if (double.IsNaN(x) || x < 0) return double.NaN;
        if (x == 0) return double.PositiveInfinity;
        if ((nu == 0.0 || nu == 1.0) && x <= 2.0) return Math.Exp(x) * BesselKSmall((int)nu, x);
        // e^{x}K_ν(x) ~ √(π/2x) Σ c_k(4ν²)/xᵏ; 0 at infinity. Below the cutoff the trapezoid's aliasing error,
        // about exp(-2π²/(h²x)), is negligible; above it the Gaussian peak at t = 0 gets too narrow for h = 0.02.
        if (x > LargeArgument) return Math.Sqrt(Math.PI / (2 * x)) * ModifiedBesselAsymptotic(4 * nu * nu, x, alternating: false);
        // e^{x}K_ν(x) = ∫₀^∞ e^{-x(cosh t - 1)} cosh(νt) dt; the integrand decays double-exponentially, so the
        // trapezoid rule converges exponentially in 1/h.
        return DecayingTrapezoid(t => Math.Exp(-x * (Math.Cosh(t) - 1)) * Math.Cosh(nu * t),
            t => x * (Math.Cosh(t) - 1) - Math.Abs(nu) * t > ExpUnderflow);
    }

    /// <summary>The modified Bessel function of the second kind K_ν(x), x &gt; 0.</summary>
    public static double BesselK(double nu, double x)
    {
        if (double.IsPositiveInfinity(x)) return 0;
        if ((nu == 0.0 || nu == 1.0) && x > 0 && x <= 2.0) return BesselKSmall((int)nu, x);
        return BesselKScaled(nu, x) * Math.Exp(-x);
    }

    /// <summary>The spherical Bessel function j₀(x) = sin(x)/x.</summary>
    public static double SphericalBesselJ0(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        if (double.IsInfinity(x)) return 0;
        if (Math.Abs(x) < 1e-4) return 1 - x * x / 6;
        return ExactTrig.Sin(x) / x;
    }

    // ∫₀^∞ f for a smooth, decaying f: unit-width panels of 32-node Gauss–Legendre up to where 'beyond' holds.
    private static double DecayingGaussLegendre(Func<double, double> f, Func<double, bool> beyond)
    {
        double sum = 0;
        for (int panel = 0; panel < 2000; panel++)
        {
            if (beyond(panel)) break;
            sum += GaussLegendre(panel, panel + 1, 32, f);
        }
        return sum;
    }

    // Trapezoid rule on [0, ∞) for an EVEN integrand that decays double-exponentially (half the full-line rule, which
    // converges exponentially in 1/h), stopping where 'beyond' holds.
    private static double DecayingTrapezoid(Func<double, double> f, Func<double, bool> beyond)
    {
        const double H = 0.02;
        double sum = 0.5 * f(0);
        for (int i = 1; i < 100000; i++)
        {
            double t = i * H;
            if (beyond(t)) break;
            sum += f(t);
        }
        return sum * H;
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<int, (double[] X, double[] W)> GaussLegendreRules =
        new System.Collections.Concurrent.ConcurrentDictionary<int, (double[] X, double[] W)>();

    // Gauss–Legendre quadrature of f over [a, b] with n nodes (nodes by Newton's method on Pₙ, cached per n).
    private static double GaussLegendre(double a, double b, int n, Func<double, double> f)
    {
        var (nodes, weights) = GaussLegendreRules.GetOrAdd(n, ComputeGaussLegendre);
        double mid = 0.5 * (a + b), half = 0.5 * (b - a), sum = 0;
        for (int i = 0; i < n; i++) sum += weights[i] * f(mid + half * nodes[i]);
        return sum * half;
    }

    /// <summary>The n-node Gauss–Legendre rule on [-1, 1] (nodes, weights), as the CPU quadratures use it.</summary>
    internal static (double[] X, double[] W) GaussLegendreRule(int n) => GaussLegendreRules.GetOrAdd(n, ComputeGaussLegendre);

    private static (double[] X, double[] W) ComputeGaussLegendre(int n)
    {
        var x = new double[n];
        var w = new double[n];
        for (int i = 0; i < n; i++)
        {
            double z = Math.Cos(Math.PI * (i + 0.75) / (n + 0.5)), pp = 0;
            for (int iter = 0; iter < 100; iter++)
            {
                double p1 = 1, p2 = 0;
                for (int j = 1; j <= n; j++)
                {
                    double p3 = p2;
                    p2 = p1;
                    p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
                }
                pp = n * (z * p1 - p2) / (z * z - 1);
                double dz = p1 / pp;
                z -= dz;
                if (Math.Abs(dz) < 1e-16) break;
            }
            x[i] = z;
            w[i] = 2 / ((1 - z * z) * pp * pp);
        }
        return (x, w);
    }

    /// <summary>J_ν(x) for real, non-integer ν and 0 &lt; x ≤ ~40 (Schläfli's integral).</summary>
    private static double BesselJFractional(double nu, double x)
    {
        double first = GaussLegendre(0, Math.PI, 96, tau => Math.Cos(nu * tau - x * Math.Sin(tau)));
        double second = DecayingGaussLegendre(t => Math.Exp(-x * Math.Sinh(t) - nu * t), t => x * Math.Sinh(t) + nu * t > ExpUnderflow);
        return (first - Math.Sin(nu * Math.PI) * second) / Math.PI;
    }

    // ---- Airy -------------------------------------------------------------------------------------------------

    private const double AiryC1 = 0.355028053887817239;   // Ai(0)
    private const double AiryC2 = 0.258819403792806798;   // -Ai'(0)

    /// <summary>The Airy function Ai(x).</summary>
    public static double AiryAi(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        if (double.IsPositiveInfinity(x)) return 0;
        if (double.IsNegativeInfinity(x)) return 0;
        if (x >= -5 && x <= 1)
        {
            // Maclaurin: Ai = c₁f - c₂g (terms stay below ~e^{7.5} on this interval).
            double x3 = x * x * x, f = 1, g = x, tf = 1, tg = x;
            for (int k = 1; k < 200; k++)
            {
                tf *= x3 / ((3.0 * k - 1) * (3.0 * k));
                tg *= x3 / ((3.0 * k) * (3.0 * k + 1));
                f += tf;
                g += tg;
                if (Math.Abs(tf) + Math.Abs(tg) < 1e-18 * (Math.Abs(f) + Math.Abs(g))) break;
            }
            return AiryC1 * f - AiryC2 * g;
        }
        double z = Math.Abs(x), zeta = 2.0 / 3.0 * z * Math.Sqrt(z);
        if (x > 0) return Math.Sqrt(x / 3) / Math.PI * BesselK(1.0 / 3.0, zeta);
        if (z <= 15) return Math.Sqrt(z) / 3 * (BesselJFractional(1.0 / 3.0, zeta) + BesselJFractional(-1.0 / 3.0, zeta));
        // DLMF 9.7.9: Ai(-z) ~ π^{-1/2} z^{-1/4}[sin(ζ+π/4) Σ(-1)ᵏu₂ₖζ^{-2k} - cos(ζ+π/4) Σ(-1)ᵏu₂ₖ₊₁ζ^{-2k-1}].
        double u = 1, even = 1, odd = 0, power = 1, last = double.MaxValue;
        for (int k = 1; k < 60; k++)
        {
            u *= (6.0 * k - 5) * (6.0 * k - 3) * (6.0 * k - 1) / ((2.0 * k - 1) * 216.0 * k);
            power /= zeta;
            double term = u * power;
            if (term > last) break;
            last = term;
            int half = k / 2;
            double signed = (half % 2 == 0 ? 1 : -1) * term;
            if (k % 2 == 0) even += signed; else odd += signed;
            if (term < 1e-17) break;
        }
        // The phase ζ + π/4 for large z: ζ = (2/3)z^{3/2} reaches 6.7e20 at z = 1e14, where one ulp is 131072, so ζ
        // is carried as a double-double hi + lo and sin/cos(ζ + π/4) expanded so ExactTrig reduces hi exactly.
        // lo reaches ulp(hi)/2 (4e28 at z = 1e30), so it too is reduced exactly, and π/4 is applied last, by
        // sin/cos(θ + π/4) = (sin θ ± cos θ)/√2: added to such an lo, π/4 rounded away entirely.
        ZetaDoubleDouble(z, out double hi, out double lo);
        double sh = ExactTrig.Sin(hi), ch = ExactTrig.Cos(hi), sl = ExactTrig.Sin(lo), cl = ExactTrig.Cos(lo);
        double sinTheta = sh * cl + ch * sl, cosTheta = ch * cl - sh * sl;
        double sinPhase = (sinTheta + cosTheta) / Sqrt2, cosPhase = (cosTheta - sinTheta) / Sqrt2;
        return (sinPhase * even - cosPhase * odd) / (Math.Sqrt(Math.PI) * Math.Pow(z, 0.25));
    }

    // a·b = p + e exactly (Dekker's product with Veltkamp splitting; no FMA, so it also runs on .NET Framework).
    private static void TwoProduct(double a, double b, out double p, out double e)
    {
        p = a * b;
        Split(a, out double ah, out double al);
        Split(b, out double bh, out double bl);
        e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    }

    private static void Split(double a, out double hi, out double lo)
    {
        double t = 134217729.0 * a;   // 2^27 + 1
        hi = t - (t - a);
        lo = a - hi;
    }

    // ζ = (2/3)·z·√z as an unevaluated sum hi + lo good to ~1e-32 relative.
    private static void ZetaDoubleDouble(double z, out double hi, out double lo)
    {
        double root = Math.Sqrt(z);
        TwoProduct(root, root, out double sq, out double sqErr);
        double rootLo = ((z - sq) - sqErr) / (2 * root);                // √z ≈ root + rootLo
        TwoProduct(z, root, out double m, out double mErr);
        double mLo = mErr + z * rootLo;                                  // z√z ≈ m + mLo
        const double TwoThirds = 2.0 / 3.0;
        TwoProduct(3.0, TwoThirds, out double three, out double threeErr);
        double twoThirdsLo = ((2.0 - three) - threeErr) / 3.0;           // 2/3 ≈ TwoThirds + twoThirdsLo
        TwoProduct(m, TwoThirds, out double p, out double pErr);
        double pLo = pErr + m * twoThirdsLo + mLo * TwoThirds;
        hi = p + pLo;
        lo = pLo - (hi - p);
    }

    /// <summary>Ai'(x), by Richardson-extrapolated central differences of <see cref="AiryAi"/>.</summary>
    public static double AiryAiDerivative(double x)
    {
        const double H = 1e-3;
        double d1 = (AiryAi(x + H) - AiryAi(x - H)) / (2 * H);
        double d2 = (AiryAi(x + H / 2) - AiryAi(x - H / 2)) / H;
        return (4 * d2 - d1) / 3;
    }

    // ---- orthogonal polynomials (integer degree n; n < 0 gives 0, as PyTorch does) -------------------------------

    /// <summary>The kinds of orthogonal polynomial evaluated by <see cref="Polynomial"/>.</summary>
    public enum PolynomialKind
    {
        ChebyshevT, ChebyshevU, ChebyshevV, ChebyshevW, HermiteH, HermiteHe, LaguerreL, LegendreP,
    }

    /// <summary>The degree-<paramref name="n"/> polynomial of <paramref name="kind"/> at <paramref name="x"/>.</summary>
    public static double Polynomial(PolynomialKind kind, double x, int n)
    {
        if (n < 0) return 0;
        if (double.IsNaN(x)) return double.NaN;
        double previous = 1, current;
        switch (kind)
        {
            case PolynomialKind.ChebyshevT: current = x; break;
            case PolynomialKind.ChebyshevU: current = 2 * x; break;
            case PolynomialKind.ChebyshevV: current = 2 * x - 1; break;
            case PolynomialKind.ChebyshevW: current = 2 * x + 1; break;
            case PolynomialKind.HermiteH: current = 2 * x; break;
            case PolynomialKind.HermiteHe: current = x; break;
            case PolynomialKind.LaguerreL: current = 1 - x; break;
            case PolynomialKind.LegendreP: current = x; break;
            default: throw new ArgumentOutOfRangeException(nameof(kind));
        }
        if (n == 0) return previous;
        for (int k = 1; k < n; k++)
        {
            double next = kind switch
            {
                PolynomialKind.HermiteH => 2 * x * current - 2 * k * previous,
                PolynomialKind.HermiteHe => x * current - k * previous,
                PolynomialKind.LaguerreL => ((2 * k + 1 - x) * current - k * previous) / (k + 1),
                PolynomialKind.LegendreP => ((2 * k + 1) * x * current - k * previous) / (k + 1),
                _ => 2 * x * current - previous,
            };
            previous = current;
            current = next;
        }
        return current;
    }
}
