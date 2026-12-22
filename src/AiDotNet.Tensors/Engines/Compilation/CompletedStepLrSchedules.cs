using System.Linq;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>Annealing shape of every phase of <see cref="LrSchedule.OneCycleWithAnneal"/> (torch <c>anneal_strategy</c>).</summary>
public enum OneCycleAnneal
{
    /// <summary>Half cosine between each phase's start and end rates (torch <c>"cos"</c>).</summary>
    Cosine,
    /// <summary>Linear between each phase's start and end rates (torch <c>"linear"</c>).</summary>
    Linear
}

/// <summary>Amplitude policy of <see cref="LrSchedule.Cyclic(double, double, int, int, CyclicLrMode, double)"/>.</summary>
public enum CyclicLrMode
{
    /// <summary>The same amplitude every cycle.</summary>
    Triangular,
    /// <summary>The amplitude halves every cycle.</summary>
    Triangular2,
    /// <summary>The amplitude scales by gamma^step.</summary>
    ExponentialRange
}

/// <summary>
/// A schedule stepped once per optimizer step from a starting rate: step 1 runs at <see cref="Initial"/>, step N at the
/// rate after N - 1 completed steps, never below <see cref="Floor"/>. This is the per-batch convention of every
/// AiDotNet learning-rate scheduler (the optimizer reads the scheduler's rate, then steps it), so each subclass is the
/// scheduler's formula operation for operation and the fused sequence is bit-identical to the eager one.
/// </summary>
internal abstract class CompletedStepLr : LrSchedule
{
    public sealed override double GetLr(int step) => step <= 1 ? Initial : System.Math.Max(Floor, RateAfter(step - 1));

    protected abstract double Initial { get; }

    protected virtual double Floor => 0.0;

    /// <summary>The rate after <paramref name="t"/> completed steps, before the floor.</summary>
    internal abstract double RateAfter(int t);

    internal abstract FusedLrScheduleCheckpoint Checkpoint();

    internal sealed override FusedLrScheduleCheckpoint? TryCaptureCheckpoint() => Checkpoint();

    protected static void Require(bool condition, string parameter, string message)
    {
        if (!condition) throw new ArgumentOutOfRangeException(parameter, message);
    }

    protected static void RequireRate(double rate, string parameter)
        => Require(!double.IsNaN(rate) && !double.IsInfinity(rate) && rate >= 0, parameter, "Rates must be finite and not negative.");

    /// <summary>
    /// Rebuilds a schedule of this family from its checkpoint through the public factory, so a restored schedule
    /// passes the same validation as a new one and runs the same code.
    /// </summary>
    internal static LrSchedule Restore(FusedLrScheduleKind kind, double[] d, int[] i, int depth = 0)
    {
        try
        {
            return kind switch
            {
                FusedLrScheduleKind.WarmupStableDecay => new WarmupStableDecayLr(d[0], i[0], i[1], i[2], (StableDecayShape)i[3], d[1]),
                FusedLrScheduleKind.Polynomial => new PolynomialLr(d[0], i[0], d[1], d[2]),
                FusedLrScheduleKind.MultiStep => new MultiStepLr(d[0], i, d[1], d[2]),
                FusedLrScheduleKind.TriStage => new TriStageLr(d[0], i[0], i[1], i[2], d[1], d[2]),
                FusedLrScheduleKind.NoamHoldAnnealing => new NoamHoldAnnealingLr(d[0], i[0], i[1], d[1]),
                FusedLrScheduleKind.CosineWarmRestarts => new CosineWarmRestartsLr(d[0], i[0], i[1], d[1]),
                FusedLrScheduleKind.OneCycleWithAnneal => (i.Length > 2
                    ? new OneCycleWithAnnealLr(d[0], i[0], d[1], d[2], d[3], (OneCycleAnneal)i[1], i[2] != 0)
                    : OneCycleWithAnnealLr.Legacy(d[0], i[0], d[1], d[2], d[3], (OneCycleAnneal)i[1])),
                FusedLrScheduleKind.CyclicRange => new CyclicRangeLr(d[0], d[1], i[0], i[1], (CyclicLrMode)i[2], d[2]),
                FusedLrScheduleKind.Sequential => SequentialLr.FromCheckpoint(d, i, depth),
                FusedLrScheduleKind.CosineAnnealingHold => new CosineAnnealingHoldLr(d[0], i[0], d[1]),
                _ => throw new System.IO.InvalidDataException($"Serialized LR schedule kind {kind} is not a completed-step schedule."),
            };
        }
        catch (Exception ex) when (ex is ArgumentException or IndexOutOfRangeException)
        {
            throw new System.IO.InvalidDataException($"Serialized LR schedule kind {kind} is invalid: {ex.Message}", ex);
        }
    }

    internal static bool IsFamilyKind(FusedLrScheduleKind kind) => kind >= FusedLrScheduleKind.WarmupStableDecay;
}

internal sealed class WarmupStableDecayLr : CompletedStepLr
{
    private readonly double _lrMax, _endLr;
    private readonly int _warmup, _decayStart, _decaySteps;
    private readonly StableDecayShape _shape;

    public WarmupStableDecayLr(double lrMax, int warmupSteps, int decayStartStep, int decaySteps, StableDecayShape shape, double endLr)
    {
        RequireRate(lrMax, nameof(lrMax));
        Require(warmupSteps >= 0, nameof(warmupSteps), "Warmup steps cannot be negative.");
        Require(decayStartStep >= warmupSteps, nameof(decayStartStep), "Decay cannot start before warmup ends.");
        Require(decaySteps >= 0, nameof(decaySteps), "Decay steps cannot be negative.");
        Require(Enum.IsDefined(typeof(StableDecayShape), shape), nameof(shape), "Undefined decay shape.");
        Require(endLr >= 0 && endLr <= lrMax, nameof(endLr), "End rate must lie in [0, lrMax].");
        _lrMax = lrMax; _warmup = warmupSteps; _decayStart = decayStartStep; _decaySteps = decaySteps; _shape = shape; _endLr = endLr;
    }

    protected override double Initial => RateAfter(0);

    internal override double RateAfter(int t)
    {
        if (t < _warmup) return _lrMax * t / _warmup;
        if (t < _decayStart) return _lrMax;
        if (_decaySteps == 0) return _endLr;
        double progress = System.Math.Min(1.0, (double)(t - _decayStart) / _decaySteps);
        double factor = _shape switch
        {
            StableDecayShape.Cosine => (1 + System.Math.Cos(System.Math.PI * progress)) / 2,
            StableDecayShape.OneMinusSqrt => 1 - System.Math.Sqrt(progress),
            _ => 1 - progress
        };
        return _endLr + (_lrMax - _endLr) * factor;
    }

    internal override FusedLrScheduleCheckpoint Checkpoint()
        => new(FusedLrScheduleKind.WarmupStableDecay, new[] { _lrMax, _endLr }, new[] { _warmup, _decayStart, _decaySteps, (int)_shape });
}

internal sealed class PolynomialLr : CompletedStepLr
{
    private readonly double _lr0, _power, _endLr;
    private readonly int _total;

    public PolynomialLr(double lr0, int totalSteps, double power, double endLr)
    {
        RequireRate(lr0, nameof(lr0));
        RequireRate(endLr, nameof(endLr));
        Require(totalSteps > 0, nameof(totalSteps), "Total steps must be positive.");
        Require(power > 0 && !double.IsInfinity(power), nameof(power), "Power must be positive and finite.");
        _lr0 = lr0; _total = totalSteps; _power = power; _endLr = endLr;
    }

    protected override double Initial => _lr0;
    protected override double Floor => _endLr;

    internal override double RateAfter(int t)
    {
        if (t >= _total) return _endLr;
        double progress = 1.0 - (double)t / _total;
        return (_lr0 - _endLr) * System.Math.Pow(progress, _power) + _endLr;
    }

    internal override FusedLrScheduleCheckpoint Checkpoint()
        => new(FusedLrScheduleKind.Polynomial, new[] { _lr0, _power, _endLr }, new[] { _total });
}

internal sealed class MultiStepLr : CompletedStepLr
{
    private readonly double _lr0, _gamma, _min;
    private readonly int[] _milestones;
    private readonly double[] _rates;

    public MultiStepLr(double lr0, System.Collections.Generic.IReadOnlyList<int> milestones, double gamma, double minLr)
    {
        RequireRate(lr0, nameof(lr0));
        RequireRate(minLr, nameof(minLr));
        if (milestones is null || milestones.Count == 0)
            throw new ArgumentOutOfRangeException(nameof(milestones), "Milestones cannot be empty.");
        for (int k = 1; k < milestones.Count; k++)
            Require(milestones[k] > milestones[k - 1], nameof(milestones), "Milestones must be strictly increasing.");
        Require(gamma > 0 && gamma <= 1, nameof(gamma), "Gamma must be in (0, 1].");
        _lr0 = lr0; _gamma = gamma; _min = minLr;
        int n = milestones.Count;
        _milestones = new int[n];
        for (int k = 0; k < n; k++) _milestones[k] = milestones[k];
        // Precompute exact lr0 * Math.Pow(gamma, k) for each milestone count k in [0..n]
        _rates = new double[n + 1];
        for (int k = 0; k <= n; k++) _rates[k] = lr0 * System.Math.Pow(gamma, k);
    }

    protected override double Initial => _lr0;
    protected override double Floor => _min;

    internal override double RateAfter(int t)
    {
        int n = _milestones.Length;
        int decayCount;
        if (n <= 8)
        {
            decayCount = 0;
            for (int k = 0; k < n; k++)
            {
                if (t < _milestones[k]) break;
                decayCount++;
            }
        }
        else
        {
            // Upper-bound binary search: count of milestones <= t
            int lo = 0, hi = n;
            while (lo < hi)
            {
                int mid = (lo + hi) >> 1;
                if (_milestones[mid] <= t) lo = mid + 1; else hi = mid;
            }
            decayCount = lo;
        }
        return _rates[decayCount];
    }

    internal override FusedLrScheduleCheckpoint Checkpoint()
        => new(FusedLrScheduleKind.MultiStep, new[] { _lr0, _gamma, _min }, (int[])_milestones.Clone());
}

internal sealed class TriStageLr : CompletedStepLr
{
    private readonly double _lr0, _min, _power;
    private readonly int _warmup, _hold, _total;

    public TriStageLr(double lr0, int warmupSteps, int holdSteps, int totalSteps, double minLr, double decayPower)
    {
        RequireRate(lr0, nameof(lr0));
        RequireRate(minLr, nameof(minLr));
        Require(warmupSteps >= 0, nameof(warmupSteps), "Warmup steps cannot be negative.");
        Require(holdSteps >= 0, nameof(holdSteps), "Hold steps cannot be negative.");
        Require(totalSteps > 0, nameof(totalSteps), "Total steps must be positive.");
        Require((long)warmupSteps + holdSteps <= totalSteps, nameof(holdSteps), "Warmup and hold exceed the run.");
        Require(decayPower > 0 && !double.IsInfinity(decayPower), nameof(decayPower), "Decay power must be positive and finite.");
        _lr0 = lr0; _warmup = warmupSteps; _hold = holdSteps; _total = totalSteps; _min = minLr; _power = decayPower;
    }

    protected override double Initial => System.Math.Max(_min, RateAfter(0));
    protected override double Floor => _min;

    internal override double RateAfter(int t)
    {
        if (t < _warmup) return _min + (_lr0 - _min) * (t + 1) / _warmup;
        int decayStart = _warmup + _hold;
        if (t < decayStart) return _lr0;
        int decaySteps = _total - decayStart;
        if (decaySteps <= 0 || t >= _total) return _min;
        double progress = (double)(t - decayStart) / decaySteps;
        double remaining = System.Math.Pow(1.0 - progress, _power);
        return _min + (_lr0 - _min) * remaining;
    }

    internal override FusedLrScheduleCheckpoint Checkpoint()
        => new(FusedLrScheduleKind.TriStage, new[] { _lr0, _min, _power }, new[] { _warmup, _hold, _total });
}

internal sealed class NoamHoldAnnealingLr : CompletedStepLr
{
    private readonly double _peak, _decayRate;
    private readonly int _warmup, _hold;

    public NoamHoldAnnealingLr(double peak, int warmupSteps, int holdSteps, double decayRate)
    {
        Require(!double.IsNaN(peak) && !double.IsInfinity(peak) && peak > 0, nameof(peak), "Peak rate must be finite and positive.");
        Require(warmupSteps > 0, nameof(warmupSteps), "Warmup steps must be positive.");
        Require(holdSteps >= 0, nameof(holdSteps), "Hold steps must be non-negative.");
        Require(!double.IsNaN(decayRate) && !double.IsInfinity(decayRate) && decayRate > 0, nameof(decayRate), "Decay rate must be finite and positive.");
        _peak = peak; _warmup = warmupSteps; _hold = holdSteps; _decayRate = decayRate;
    }

    protected override double Initial => RateAfter(0);

    internal override double RateAfter(int t)
    {
        double trainingStep = t + 1.0;
        if (trainingStep < _warmup) return _peak * trainingStep / _warmup;
        // In double: warmup + hold can exceed int.MaxValue, and an int sum would wrap negative and skip the hold.
        if (trainingStep < (double)_warmup + _hold) return _peak;
        double decayStep = trainingStep - _hold;
        return _peak * System.Math.Pow(_warmup / decayStep, _decayRate);
    }

    internal override FusedLrScheduleCheckpoint Checkpoint()
        => new(FusedLrScheduleKind.NoamHoldAnnealing, new[] { _peak, _decayRate }, new[] { _warmup, _hold });
}

internal sealed class CosineWarmRestartsLr : CompletedStepLr
{
    private readonly double _lr0, _etaMin;
    private readonly int _t0, _tMult;

    public CosineWarmRestartsLr(double lr0, int t0, int tMult, double etaMin)
    {
        RequireRate(lr0, nameof(lr0));
        RequireRate(etaMin, nameof(etaMin));
        Require(t0 > 0, nameof(t0), "T_0 must be positive.");
        Require(tMult >= 1, nameof(tMult), "T_mult must be >= 1.");
        _lr0 = lr0; _t0 = t0; _tMult = tMult; _etaMin = etaMin;
    }

    protected override double Initial => _lr0;
    // The eager schedule returns its formula unfloored; etaMin + a non-negative term never rounds below etaMin, so
    // the floor is the identity here and only states the bound.
    protected override double Floor => _etaMin;

    internal override double RateAfter(int t)
    {
        long accumulated = 0;
        double currentPeriod = _t0;
        if (_tMult == 1)
        {
            // Fixed-length periods: the restart loop below would take t / t0 iterations per call, O(N^2) over a run.
            accumulated = (long)(t / _t0) * _t0;
        }
        else
        {
            // Periods grow geometrically, so this runs O(log t) times.
            while (accumulated + currentPeriod <= t)
            {
                accumulated += (long)currentPeriod;
                currentPeriod *= _tMult;
            }
        }
        double position = t - accumulated;
        double cosine = System.Math.Cos(System.Math.PI * position / currentPeriod);
        return _etaMin + 0.5 * (_lr0 - _etaMin) * (1 + cosine);
    }

    internal override FusedLrScheduleCheckpoint Checkpoint()
        => new(FusedLrScheduleKind.CosineWarmRestarts, new[] { _lr0, _etaMin }, new[] { _t0, _tMult });
}

/// <summary>
/// PyTorch <c>torch.optim.lr_scheduler.OneCycleLR</c>, operation for operation. Two phases: <c>initial -> max</c>
/// ending at step <c>pct_start * total_steps - 1</c>, then <c>max -> min</c> ending at <c>total_steps - 1</c>. With
/// <c>three_phase</c>: <c>initial -> max</c> to <c>pct_start * total_steps - 1</c>, <c>max -> initial</c> to
/// <c>2 * pct_start * total_steps - 2</c>, then <c>initial -> min</c> to <c>total_steps - 1</c>. The anneal shape
/// (torch <c>anneal_strategy</c>) applies to every phase; <c>initial = max / div_factor</c> and
/// <c>min = initial / final_div_factor</c>. Past the last step the rate stays at <c>min</c> (torch raises there).
/// </summary>
internal sealed class OneCycleWithAnnealLr : CompletedStepLr
{
    private readonly double _lrMax, _pctStart, _divFactor, _finalDivFactor, _initialLr, _finalLr;
    private readonly int _total;
    private readonly OneCycleAnneal _anneal;
    private readonly bool _threePhase;

    // A checkpoint written before the torch phase boundaries (two ints, no three-phase flag) resumes on the
    // trajectory it was saved from: warmup over (int)(total * pctStart) completed steps, linear ramp, anneal to total.
    private readonly bool _legacy;
    private readonly int _legacyWarmupSteps, _legacyAnnealSteps;

    /// <summary>Restores a checkpoint saved by the earlier schedule, keeping its trajectory.</summary>
    internal static OneCycleWithAnnealLr Legacy(double lrMax, int totalSteps, double pctStart, double divFactor,
        double finalDivFactor, OneCycleAnneal anneal)
        => new(lrMax, totalSteps, pctStart, divFactor, finalDivFactor, anneal, threePhase: false, legacy: true);

    public OneCycleWithAnnealLr(double lrMax, int totalSteps, double pctStart, double divFactor, double finalDivFactor,
        OneCycleAnneal anneal, bool threePhase = false)
        : this(lrMax, totalSteps, pctStart, divFactor, finalDivFactor, anneal, threePhase, legacy: false)
    {
    }

    private OneCycleWithAnnealLr(double lrMax, int totalSteps, double pctStart, double divFactor, double finalDivFactor,
        OneCycleAnneal anneal, bool threePhase, bool legacy)
    {
        Require(!double.IsNaN(lrMax) && !double.IsInfinity(lrMax) && lrMax > 0, nameof(lrMax), "Max rate must be finite and positive.");
        Require(totalSteps > 0, nameof(totalSteps), "Total steps must be positive.");
        Require(pctStart >= 0 && pctStart < 1, nameof(pctStart), "pctStart must be in [0, 1).");
        Require(!threePhase || pctStart <= 0.5, nameof(pctStart), "A three-phase cycle needs pctStart <= 0.5.");
        Require(divFactor > 0 && !double.IsInfinity(divFactor), nameof(divFactor), "divFactor must be positive.");
        Require(finalDivFactor > 0 && !double.IsInfinity(finalDivFactor), nameof(finalDivFactor), "finalDivFactor must be positive.");
        Require(Enum.IsDefined(typeof(OneCycleAnneal), anneal), nameof(anneal), "Undefined anneal shape.");
        _lrMax = lrMax; _total = totalSteps; _pctStart = pctStart; _divFactor = divFactor; _finalDivFactor = finalDivFactor;
        _anneal = anneal; _threePhase = threePhase; _legacy = legacy;
        _legacyWarmupSteps = (int)(totalSteps * pctStart);
        _legacyAnnealSteps = totalSteps - _legacyWarmupSteps;
        _initialLr = lrMax / divFactor;
        _finalLr = _initialLr / finalDivFactor;
        // Each factor alone can be valid while the quotient is not: lrMax / double.Epsilon overflows to infinity.
        RequireRate(_initialLr, nameof(divFactor));
        RequireRate(_finalLr, nameof(finalDivFactor));
    }

    protected override double Initial => _initialLr;

    internal override double RateAfter(int t)
    {
        if (_legacy) return LegacyRateAfter(t);
        double peakEnd = _total * _pctStart - 1;
        double lastStep = _total - 1;
        if (t >= lastStep) return _finalLr;
        if (t <= peakEnd) return Anneal(_initialLr, _lrMax, peakEnd > 0 ? t / peakEnd : 1.0);
        if (_threePhase)
        {
            double returnEnd = 2.0 * _total * _pctStart - 2;   // promoted first: 2 * int overflows for large totals
            if (t <= returnEnd)
            {
                double returnSpan = returnEnd - peakEnd;
                return Anneal(_lrMax, _initialLr, returnSpan > 0 ? (t - peakEnd) / returnSpan : 1.0);
            }

            double tailSpan = lastStep - returnEnd;
            return Anneal(_initialLr, _finalLr, tailSpan > 0 ? (t - returnEnd) / tailSpan : 1.0);
        }

        double span = lastStep - peakEnd;
        return Anneal(_lrMax, _finalLr, span > 0 ? (t - peakEnd) / span : 1.0);
    }

    private double LegacyRateAfter(int t)
    {
        if (t >= _total) return _finalLr;
        if (t < _legacyWarmupSteps)
        {
            double progress = (double)t / _legacyWarmupSteps;
            return _initialLr + (_lrMax - _initialLr) * progress;
        }
        double annealProgress = (double)(t - _legacyWarmupSteps) / _legacyAnnealSteps;
        if (_anneal == OneCycleAnneal.Cosine)
        {
            double cosineValue = (1 + System.Math.Cos(System.Math.PI * annealProgress)) / 2;
            return _finalLr + (_lrMax - _finalLr) * cosineValue;
        }
        return _lrMax - (_lrMax - _finalLr) * annealProgress;
    }

    private double Anneal(double start, double end, double pct)
        => _anneal == OneCycleAnneal.Cosine
            ? end + (start - end) / 2.0 * (System.Math.Cos(System.Math.PI * pct) + 1)   // torch _annealing_cos
            : (end - start) * pct + start;                                            // torch _annealing_linear

    internal override FusedLrScheduleCheckpoint Checkpoint()
        => new(FusedLrScheduleKind.OneCycleWithAnneal, new[] { _lrMax, _pctStart, _divFactor, _finalDivFactor },
            _legacy ? new[] { _total, (int)_anneal } : new[] { _total, (int)_anneal, _threePhase ? 1 : 0 });
}

internal sealed class CyclicRangeLr : CompletedStepLr
{
    private readonly double _base, _max, _gamma;
    private readonly int _up, _down;
    private readonly CyclicLrMode _mode;

    public CyclicRangeLr(double lrBase, double lrMax, int stepSizeUp, int stepSizeDown, CyclicLrMode mode, double gamma)
    {
        RequireRate(lrBase, nameof(lrBase));
        Require(!double.IsNaN(lrMax) && !double.IsInfinity(lrMax) && lrMax > lrBase, nameof(lrMax), "Max rate must exceed the base rate.");
        Require(stepSizeUp > 0, nameof(stepSizeUp), "Step size up must be positive.");
        Require(stepSizeDown > 0, nameof(stepSizeDown), "Step size down must be positive.");
        Require(Enum.IsDefined(typeof(CyclicLrMode), mode), nameof(mode), "Undefined cyclic mode.");
        Require(gamma > 0 && gamma <= 1, nameof(gamma), "Gamma must be in (0, 1].");
        _base = lrBase; _max = lrMax; _up = stepSizeUp; _down = stepSizeDown; _mode = mode; _gamma = gamma;
    }

    protected override double Initial => _base;

    internal override double RateAfter(int t)
    {
        // In long: both phase lengths can pass validation while their sum exceeds int.MaxValue.
        long cycleLength = (long)_up + _down;
        long cycle = t / cycleLength;
        long position = t % cycleLength;
        double scale = position < _up
            ? (double)position / _up
            : 1.0 - (double)(position - _up) / _down;
        scale = System.Math.Max(0.0, System.Math.Min(1.0, scale));
        double amplitude = _max - _base;
        if (_mode == CyclicLrMode.Triangular2) amplitude = amplitude / System.Math.Pow(2, cycle);
        else if (_mode == CyclicLrMode.ExponentialRange) amplitude = amplitude * System.Math.Pow(_gamma, t);
        double rate = _base + amplitude * scale;
        return System.Math.Max(_base, System.Math.Min(_max, rate));
    }

    internal override FusedLrScheduleCheckpoint Checkpoint()
        => new(FusedLrScheduleKind.CyclicRange, new[] { _base, _max, _gamma }, new[] { _up, _down, (int)_mode });
}

internal sealed class CosineAnnealingHoldLr : CompletedStepLr
{
    private readonly double _lr0, _etaMin;
    private readonly int _tMax;

    public CosineAnnealingHoldLr(double lr0, int tMax, double etaMin)
    {
        RequireRate(lr0, nameof(lr0));
        RequireRate(etaMin, nameof(etaMin));
        Require(tMax > 0, nameof(tMax), "T_max must be positive.");
        _lr0 = lr0; _tMax = tMax; _etaMin = etaMin;
    }

    protected override double Initial => _lr0;

    internal override double RateAfter(int t)
    {
        int effective = System.Math.Min(t, _tMax);
        double cosine = System.Math.Cos(System.Math.PI * effective / _tMax);
        return _etaMin + 0.5 * (_lr0 - _etaMin) * (1 + cosine);
    }

    internal override FusedLrScheduleCheckpoint Checkpoint()
        => new(FusedLrScheduleKind.CosineAnnealingHold, new[] { _lr0, _etaMin }, new[] { _tMax });
}

/// <summary>
/// Runs schedule k after milestone k - 1, as the eager <c>SequentialLRScheduler</c> stepped per batch. The eager
/// scheduler steps only its active child, and it steps the new child once in the same call that switches to it. So
/// optimizer step milestone + 1 still runs the earlier child after milestone completed steps, and step milestone + 2
/// runs the new child after one completed step of its own (its <c>GetLr(2)</c>). The child's own start rate,
/// <c>GetLr(1)</c>, is never used. That is the eager sequence, which the fused one must equal bit for bit.
/// </summary>
internal sealed class SequentialLr : LrSchedule
{
    private readonly LrSchedule[] _schedules;
    private readonly int[] _milestones;

    public SequentialLr(System.Collections.Generic.IReadOnlyList<LrSchedule> schedules, System.Collections.Generic.IReadOnlyList<int> milestones)
    {
        if (schedules is null || schedules.Count == 0) throw new ArgumentOutOfRangeException(nameof(schedules), "Schedules cannot be empty.");
        int sc = schedules.Count;
        var schedArr = new LrSchedule[sc];
        for (int k = 0; k < sc; k++)
        {
            var s = schedules[k];
            if (s is null) throw new ArgumentOutOfRangeException(nameof(schedules), "Schedules cannot contain null.");
            schedArr[k] = s;
        }
        if (milestones is null || milestones.Count != sc - 1)
            throw new ArgumentOutOfRangeException(nameof(milestones), "Milestones must number one fewer than the schedules.");
        var msArr = new int[sc - 1];
        for (int k = 0; k < msArr.Length; k++)
        {
            msArr[k] = milestones[k];
            if (k > 0 && msArr[k] <= msArr[k - 1])
                throw new ArgumentOutOfRangeException(nameof(milestones), "Milestones must be strictly increasing.");
        }
        _schedules = schedArr;
        _milestones = msArr;
    }

    public override double GetLr(int step)
    {
        int completed = step <= 1 ? 0 : step - 1;
        if (completed == 0) return _schedules[0].GetLr(1);
        int index = 0;
        while (index < _milestones.Length && completed >= _milestones[index]) index++;
        int start = index == 0 ? 0 : _milestones[index - 1];
        return _schedules[index].GetLr(completed - start + 1);
    }

    // Layout: Ints = [count, milestones (count - 1), then per child: kind, doubles, ints, child ints],
    // Doubles = the children's doubles in order.
    internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint()
    {
        var ints = new System.Collections.Generic.List<int> { _schedules.Length };
        ints.AddRange(_milestones);
        var doubles = new System.Collections.Generic.List<double>();
        foreach (var child in _schedules)
        {
            var c = child.TryCaptureCheckpoint();
            if (c is null) return null;
            ints.Add((int)c.Kind); ints.Add(c.Doubles.Length); ints.Add(c.Ints.Length);
            ints.AddRange(c.Ints);
            doubles.AddRange(c.Doubles);
        }
        return new FusedLrScheduleCheckpoint(FusedLrScheduleKind.Sequential, doubles.ToArray(), ints.ToArray());
    }

    /// <summary>Deepest nesting of Sequential schedules a checkpoint may hold. Each level costs stack frames on restore,
    /// so an unbounded crafted payload could overflow the stack, which cannot be caught.</summary>
    internal const int MaxCheckpointNestingDepth = 32;

    internal static SequentialLr FromCheckpoint(double[] d, int[] i, int depth)
    {
        if (depth >= MaxCheckpointNestingDepth)
            throw new ArgumentOutOfRangeException(nameof(depth), $"Sequential schedules nest deeper than {MaxCheckpointNestingDepth} levels.");
        int count = i[0];
        if (count <= 0 || count > i.Length) throw new ArgumentOutOfRangeException(nameof(i), "Bad sequential schedule count.");
        var milestones = new int[count - 1];
        if (count > 1) Array.Copy(i, 1, milestones, 0, count - 1);
        int ip = count, dp = 0;
        var children = new LrSchedule[count];
        for (int k = 0; k < count; k++)
        {
            if (ip > i.Length - 3)
                throw new ArgumentOutOfRangeException(nameof(i), "Sequential child header overruns the checkpoint.");
            var kind = (FusedLrScheduleKind)i[ip];
            int nd = i[ip + 1], ni = i[ip + 2];
            ip += 3;
            // Compare against the remaining room (no ip + ni sum, which a crafted length could overflow)
            // before either array is allocated.
            if (nd < 0 || ni < 0 || ni > i.Length - ip || nd > d.Length - dp)
                throw new ArgumentOutOfRangeException(nameof(i), "Sequential child payload overruns the checkpoint.");
            var cd = nd == 0 ? Array.Empty<double>() : new double[nd];
            if (nd > 0) Array.Copy(d, dp, cd, 0, nd);
            var ci = ni == 0 ? Array.Empty<int>() : new int[ni];
            if (ni > 0) Array.Copy(i, ip, ci, 0, ni);
            children[k] = new FusedLrScheduleCheckpoint(kind, cd, ci).ToSchedule(depth + 1);
            ip += ni; dp += nd;
        }
        if (ip != i.Length || dp != d.Length) throw new ArgumentOutOfRangeException(nameof(i), "Sequential checkpoint has trailing data.");
        return new SequentialLr(children, milestones);
    }
}
