using System.Runtime.CompilerServices;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// Decay shape applied AFTER the linear-warmup ramp in <see cref="LrSchedule.LinearWarmup"/>.
/// Mirrors <c>AiDotNet.LearningRateSchedulers.LinearWarmupScheduler.DecayMode</c> so the
/// fused mapping reproduces the eager scheduler exactly.
/// </summary>
public enum WarmupDecayMode
{
    /// <summary>Hold the peak learning rate after warmup.</summary>
    Constant,
    /// <summary>Linearly decay from peak to <c>endLr</c> over the post-warmup steps.</summary>
    Linear,
    /// <summary>Cosine-anneal from peak to <c>endLr</c> over the post-warmup steps.</summary>
    Cosine
}

/// <summary>
/// Decay shape of the final phase of <see cref="LrSchedule.WarmupStableDecay"/>. Mirrors
/// <c>AiDotNet.LearningRateSchedulers.WarmupStableDecayScheduler.DecayShape</c>.
/// </summary>
public enum StableDecayShape
{
    /// <summary>Linear from the peak to the end rate.</summary>
    Linear,
    /// <summary>Half cosine from the peak to the end rate.</summary>
    Cosine,
    /// <summary>1 - sqrt(progress).</summary>
    OneMinusSqrt
}

/// <summary>
/// Per-step learning-rate schedule used by the fused-compiled training path.
/// Implementations must be pure and allocation-free — they're called inside
/// the tight <c>Step()</c> loop, once per optimizer step.
///
/// PyTorch's <c>torch.optim.lr_scheduler</c> runs in managed-language code
/// between optimizer steps and pays per-step dispatch overhead. The fused
/// kernels here already take <c>lr</c> as a per-call scalar, so co-locating
/// the schedule formula with the kernel-call wrapper lets schedule evaluation
/// happen inline (3–5 cycles) instead of via a separate Python-level callback.
/// </summary>
public abstract class LrSchedule
{
    /// <summary>
    /// Resolves the learning rate for a 1-indexed optimizer step.
    /// </summary>
    /// <param name="step">1-indexed step counter — matches Adam bias-correction
    /// convention so the same counter feeds both the schedule and the moment
    /// debiasing without an off-by-one trap.</param>
    public abstract double GetLr(int step);

    /// <summary>
    /// Captures built-in schedule parameters for compiled-training checkpoint
    /// resume. Custom schedules return null and are rejected by plan
    /// serialization rather than being restored with a different LR sequence.
    /// </summary>
    internal virtual FusedLrScheduleCheckpoint? TryCaptureCheckpoint() => null;

    /// <summary>Constant learning rate. Use this when you don't want a schedule.</summary>
    public static LrSchedule Constant(double lr) => new ConstantLr(lr);

    /// <summary>
    /// Cosine decay from <paramref name="lrMax"/> at step 1 down to
    /// <paramref name="lrMin"/> at step <paramref name="totalSteps"/>.
    /// Matches PyTorch <c>CosineAnnealingLR(eta_min=lrMin, T_max=totalSteps)</c>.
    /// </summary>
    public static LrSchedule Cosine(double lrMax, int totalSteps, double lrMin = 0.0)
        => new CosineLr(lrMax, totalSteps, lrMin);

    /// <summary>
    /// One-cycle schedule (Smith, 2018) — linear warmup from
    /// <c>lrMax / divFactor</c> to <paramref name="lrMax"/> over the first
    /// <paramref name="pctStart"/> fraction of steps, then cosine anneal down
    /// to <c>lrMax / finalDivFactor</c>. Matches PyTorch <c>OneCycleLR</c>
    /// with <c>anneal_strategy="cos"</c>.
    /// </summary>
    public static LrSchedule OneCycle(
        double lrMax, int totalSteps,
        double pctStart = 0.3, double divFactor = 25.0, double finalDivFactor = 1e4)
        => new OneCycleLr(lrMax, totalSteps, pctStart, divFactor, finalDivFactor);

    /// <summary>
    /// Multiplicative exponential decay: <c>lr0 · γ^step</c>.
    /// Matches PyTorch <c>ExponentialLR(gamma=gamma)</c>.
    /// </summary>
    public static LrSchedule Exponential(double lr0, double gamma) => new ExponentialLr(lr0, gamma);

    /// <summary>
    /// Step decay: <c>lr0 · γ^(step / stepSize)</c> (integer division).
    /// Matches PyTorch <c>StepLR(step_size=stepSize, gamma=gamma)</c>.
    /// </summary>
    public static LrSchedule Step(double lr0, int stepSize, double gamma = 0.1)
        => new StepLrImpl(lr0, stepSize, gamma);

    /// <summary>
    /// Cyclic triangular schedule (Smith, 2017) — sawtooths between
    /// <paramref name="lrBase"/> and <paramref name="lrMax"/> with period
    /// <c>2·stepSize</c>. Matches PyTorch <c>CyclicLR(mode="triangular")</c>.
    /// </summary>
    public static LrSchedule Cyclic(double lrBase, double lrMax, int stepSize)
        => new CyclicLr(lrBase, lrMax, stepSize);

    /// <summary>
    /// Linear warmup for <paramref name="warmupSteps"/> from 0 to
    /// <paramref name="lrMax"/>, followed by cosine anneal to
    /// <paramref name="lrMin"/> at step <paramref name="totalSteps"/>.
    /// This is the schedule the original Transformer paper uses and
    /// what most modern foundation-model training recipes follow.
    /// </summary>
    public static LrSchedule LinearWarmupCosine(
        double lrMax, int warmupSteps, int totalSteps, double lrMin = 0.0)
        => new LinearWarmupCosineLr(lrMax, warmupSteps, totalSteps, lrMin);

    /// <summary>
    /// Linear warmup from <paramref name="warmupInitLr"/> to <paramref name="lrMax"/>
    /// over <paramref name="warmupSteps"/> steps, then a Constant / Linear / Cosine
    /// decay to <paramref name="endLr"/> per <paramref name="decayMode"/>. This is the
    /// fused-path image of <c>AiDotNet.LearningRateSchedulers.LinearWarmupScheduler</c>:
    /// its per-step sequence uses the warmup ramp without applying the decay floor
    /// until warmup has finished (with no warmup, the first batch starts at <paramref name="lrMax"/>),
    /// so the warmup recipe runs on the captured fast path instead of the eager tape.
    /// Unlike <see cref="LinearWarmupCosine"/> (warmup→cosine only, floor 0), this honors
    /// a non-zero warmup-init, all three decay modes, and a non-zero end LR.
    /// </summary>
    public static LrSchedule LinearWarmup(
        double lrMax, int warmupSteps, int totalSteps,
        double warmupInitLr = 0.0,
        WarmupDecayMode decayMode = WarmupDecayMode.Constant,
        double endLr = 0.0)
        => new LinearWarmupLr(lrMax, warmupSteps, totalSteps, warmupInitLr, decayMode, endLr);

    // Friend-assembly checkpoint bridge for AiDotNet's historical eager scheduler.
    // Its zero-warmup initial rate differs from historical fused kind 9, so it
    // requires its own built-in representation rather than a custom adapter.
    internal static LrSchedule LegacyEagerLinearWarmup(
        double lrMax, int warmupSteps, int totalSteps,
        double warmupInitLr, WarmupDecayMode decayMode, double endLr)
        => new LinearWarmupLr(lrMax, warmupSteps, totalSteps, warmupInitLr, decayMode, endLr,
            LinearWarmupSemantics.LegacyEager);

    /// <summary>
    /// Warmup-stable-decay (WSD): a linear ramp from 0 over <paramref name="warmupSteps"/> steps, the peak rate until
    /// <paramref name="decayStartStep"/>, then a decay to <paramref name="endLr"/> over <paramref name="decaySteps"/>
    /// steps, held after. This is the fused-path image of <c>AiDotNet.LearningRateSchedulers.WarmupStableDecayScheduler</c>
    /// stepped per batch: optimizer step N runs at the rate the eager scheduler holds after N - 1 completed steps, so
    /// the two sequences are bit-identical.
    /// </summary>
    public static LrSchedule WarmupStableDecay(
        double lrMax, int warmupSteps, int decayStartStep, int decaySteps,
        StableDecayShape shape = StableDecayShape.Linear, double endLr = 0.0)
        => new WarmupStableDecayLr(lrMax, warmupSteps, decayStartStep, decaySteps, shape, endLr);

    /// <summary>
    /// Cosine annealing from <paramref name="lr0"/> to <paramref name="etaMin"/> over <paramref name="tMax"/> completed
    /// steps, then held at <paramref name="etaMin"/>. Image of
    /// <c>AiDotNet.LearningRateSchedulers.CosineAnnealingLRScheduler</c> stepped per batch, operation for operation
    /// (<see cref="Cosine"/> is PyTorch's shape over the step index and can differ from it in the last bit).
    /// </summary>
    public static LrSchedule CosineAnnealing(double lr0, int tMax, double etaMin = 0.0)
        => new CosineAnnealingHoldLr(lr0, tMax, etaMin);

    /// <summary>
    /// Polynomial decay from <paramref name="lr0"/> to <paramref name="endLr"/> over <paramref name="totalSteps"/>
    /// steps: <c>(lr0 - endLr) * (1 - t / totalSteps)^power + endLr</c> after t completed steps, then held. Image of
    /// <c>AiDotNet.LearningRateSchedulers.PolynomialLRScheduler</c> stepped per batch.
    /// </summary>
    public static LrSchedule Polynomial(double lr0, int totalSteps, double power = 1.0, double endLr = 0.0)
        => new PolynomialLr(lr0, totalSteps, power, endLr);

    /// <summary>
    /// <paramref name="lr0"/> times <paramref name="gamma"/> once per milestone reached (a milestone m counts once m
    /// steps have completed), never below <paramref name="minLr"/>. Image of
    /// <c>AiDotNet.LearningRateSchedulers.MultiStepLRScheduler</c> stepped per batch.
    /// </summary>
    public static LrSchedule MultiStep(double lr0, System.Collections.Generic.IReadOnlyList<int> milestones, double gamma = 0.1, double minLr = 0.0)
        => new MultiStepLr(lr0, milestones, gamma, minLr);

    /// <summary>
    /// Tri-stage: a linear ramp from <paramref name="minLr"/> over <paramref name="warmupSteps"/>, the peak for
    /// <paramref name="holdSteps"/>, then <c>(1 - progress)^decayPower</c> down to <paramref name="minLr"/> by
    /// <paramref name="totalSteps"/>. Image of <c>AiDotNet.LearningRateSchedulers.TriStageScheduler</c> stepped per batch.
    /// </summary>
    public static LrSchedule TriStage(double lr0, int warmupSteps, int holdSteps, int totalSteps, double minLr = 0.0, double decayPower = 1.0)
        => new TriStageLr(lr0, warmupSteps, holdSteps, totalSteps, minLr, decayPower);

    /// <summary>
    /// Noam warmup to <paramref name="peak"/>, a hold, then <c>peak * (warmup / (t + 1 - hold))^decayRate</c>. Image of
    /// <c>AiDotNet.LearningRateSchedulers.NoamHoldAnnealingScheduler</c> stepped per batch.
    /// </summary>
    public static LrSchedule NoamHoldAnnealing(double peak, int warmupSteps, int holdSteps, double decayRate)
        => new NoamHoldAnnealingLr(peak, warmupSteps, holdSteps, decayRate);

    /// <summary>
    /// SGDR cosine annealing with warm restarts: periods <c>t0, t0*tMult, t0*tMult^2, ...</c>, each a cosine from
    /// <paramref name="lr0"/> to <paramref name="etaMin"/>. Image of
    /// <c>AiDotNet.LearningRateSchedulers.CosineAnnealingWarmRestartsScheduler</c> stepped per batch.
    /// </summary>
    public static LrSchedule CosineWarmRestarts(double lr0, int t0, int tMult = 1, double etaMin = 0.0)
        => new CosineWarmRestartsLr(lr0, t0, tMult, etaMin);

    /// <summary>
    /// PyTorch <c>OneCycleLR</c> stepped per batch: from <c>lrMax / divFactor</c> up to <paramref name="lrMax"/> by
    /// step <c>pctStart * totalSteps - 1</c>, then down to <c>lrMax / divFactor / finalDivFactor</c> at step
    /// <c>totalSteps - 1</c>, each phase shaped by <paramref name="anneal"/> (torch <c>anneal_strategy</c>). With
    /// <paramref name="threePhase"/> the rate first returns to <c>lrMax / divFactor</c> by step
    /// <c>2 * pctStart * totalSteps - 2</c> and then anneals to the final rate (torch <c>three_phase=True</c>). Image of
    /// <c>AiDotNet.LearningRateSchedulers.OneCycleLRScheduler</c>.
    /// </summary>
    public static LrSchedule OneCycleWithAnneal(double lrMax, int totalSteps, double pctStart = 0.3, double divFactor = 25.0,
        double finalDivFactor = 1e4, OneCycleAnneal anneal = OneCycleAnneal.Cosine, bool threePhase = false)
        => new OneCycleWithAnnealLr(lrMax, totalSteps, pctStart, divFactor, finalDivFactor, anneal, threePhase);

    /// <summary>
    /// Cyclic rate between <paramref name="lrBase"/> and <paramref name="lrMax"/> with separate rise and fall lengths
    /// and a per-cycle amplitude policy. Image of <c>AiDotNet.LearningRateSchedulers.CyclicLRScheduler</c> stepped per
    /// batch, every mode.
    /// </summary>
    public static LrSchedule Cyclic(double lrBase, double lrMax, int stepSizeUp, int stepSizeDown, CyclicLrMode mode, double gamma = 1.0)
        => new CyclicRangeLr(lrBase, lrMax, stepSizeUp, stepSizeDown, mode, gamma);

    /// <summary>
    /// Runs <paramref name="schedules"/>[0] from the start and selects schedules[k] after milestones[k - 1]
    /// steps have completed. Each newly selected child starts at <c>GetLr(1)</c>; no child rate is skipped.
    /// </summary>
    public static LrSchedule Sequential(System.Collections.Generic.IReadOnlyList<LrSchedule> schedules, System.Collections.Generic.IReadOnlyList<int> milestones)
        => new SequentialLr(schedules, milestones);

    /// <summary>
    /// Noam schedule from "Attention Is All You Need" (Vaswani et al. 2017,
    /// §5.3): linear warmup then inverse-square-root decay —
    /// <c>lr(t) = factor · d_model^(-0.5) · min(t^(-0.5), t · warmup^(-1.5))</c>,
    /// peaking at <c>t = warmupSteps</c>. <c>t</c> is the 1-indexed optimizer
    /// step (the same 1-based counter <see cref="GetLr"/> receives), so the
    /// fused-path LR sequence is bit-identical to the eager
    /// <c>AiDotNet.LearningRateSchedulers.NoamSchedule</c>: both yield
    /// <c>lr(t=N)</c> on batch N. This lets the default Transformer recipe
    /// (Adam β₂=0.98 + Noam) run on the fused-compiled training path with a
    /// correct per-step ramp instead of falling back to the eager tape.
    /// </summary>
    /// <param name="modelDimension">Transformer model dimension (d_model); must be &gt; 0.</param>
    /// <param name="warmupSteps">Linear-warmup step count; must be &gt; 0.</param>
    /// <param name="factor">Multiplicative scale on the schedule (default 1.0, paper-faithful); must be &gt; 0.</param>
    public static LrSchedule Noam(int modelDimension, int warmupSteps, double factor = 1.0)
        => new NoamLr(modelDimension, warmupSteps, factor);

    /// <summary>
    /// A learning rate the caller sets, read on every optimizer step. Use it when the rate follows a host-side
    /// scheduler whose cadence is not one step per optimizer update - a schedule stepped at epoch ends, for example -
    /// so changing the rate does not mean reconfiguring the plan, which would restart its optimizer moments.
    /// </summary>
    /// <param name="learningRate">The initial rate: finite and not negative.</param>
    public static ExternalLrSchedule External(double learningRate) => new ExternalLrSchedule(learningRate);
}

/// <summary>
/// A learning rate set by the caller (see <see cref="LrSchedule.External"/>). The plan reads
/// <see cref="LearningRate"/> on each optimizer step, so a new value applies from the next step on.
/// </summary>
/// <remarks>
/// <para>Checkpoints keep it an external schedule: <c>ImportOptimizerState</c> restores one holding the saved rate, and
/// <see cref="ICompiledTrainingPlanIntrospection{T}.LearningRateSchedules"/> hands that instance back so the caller can
/// keep driving the restored plan. <c>ContinueOptimizerFrom</c> keeps using the same instance.</para>
/// </remarks>
public sealed class ExternalLrSchedule : LrSchedule
{
    private double _learningRate;

    /// <summary>Creates the schedule at <paramref name="learningRate"/>.</summary>
    /// <param name="learningRate">The initial rate: finite and not negative.</param>
    public ExternalLrSchedule(double learningRate)
    {
        LearningRate = learningRate;
    }

    /// <summary>The rate the next optimizer step uses: finite and not negative.</summary>
    public double LearningRate
    {
        get => System.Threading.Volatile.Read(ref _learningRate);
        set
        {
            if (double.IsNaN(value) || double.IsInfinity(value) || value < 0.0)
                throw new System.ArgumentOutOfRangeException(nameof(value), value,
                    "The learning rate must be finite and not negative.");
            System.Threading.Volatile.Write(ref _learningRate, value);
        }
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public override double GetLr(int step) => LearningRate;

    internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint()
        => new(FusedLrScheduleKind.External, new[] { LearningRate }, System.Array.Empty<int>());
}

internal sealed class ConstantLr : LrSchedule
{
    private readonly double _lr;
    public ConstantLr(double lr) { _lr = lr; }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public override double GetLr(int step) => _lr;
    internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint()
        => new(FusedLrScheduleKind.Constant, new[] { _lr }, System.Array.Empty<int>());
}

internal sealed class NoamLr : LrSchedule
{
    // Pre-computed step-invariant coefficients so GetLr is one Math.Sqrt + a
    // couple of multiplies per step (no Math.Pow), matching the eager
    // NoamSchedule's hot-path optimization:
    //   _scaledModelInvSqrt = factor · d_model^(-0.5)
    //   _scaledWarmupTerm   = _scaledModelInvSqrt · warmup^(-1.5)   (coeff on the linear branch)
    private readonly double _scaledModelInvSqrt;
    private readonly double _scaledWarmupTerm;

    public NoamLr(int modelDimension, int warmupSteps, double factor)
    {
        if (modelDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(modelDimension), "modelDimension must be positive.");
        if (warmupSteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(warmupSteps), "warmupSteps must be positive.");
        if (factor <= 0)
            throw new ArgumentOutOfRangeException(nameof(factor), "factor must be positive.");

        _scaledModelInvSqrt = factor / System.Math.Sqrt(modelDimension);
        _scaledWarmupTerm = _scaledModelInvSqrt / ((double)warmupSteps * System.Math.Sqrt(warmupSteps));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public override double GetLr(int step)
    {
        // step is 1-indexed (CompiledTrainingPlan increments _optimizerStep to 1
        // before the first GetLr call), and the paper's t is also 1-based, so
        // t = step directly — no +1 remap (unlike the eager NoamSchedule, which
        // remaps from a 0-based framework counter). The clamp guards a non-
        // positive t that would make t^(-0.5) blow up.
        int t = step < 1 ? 1 : step;
        double invSqrtBranch = _scaledModelInvSqrt / System.Math.Sqrt(t);
        double warmupBranch = _scaledWarmupTerm * t;
        return System.Math.Min(invSqrtBranch, warmupBranch);
    }

    internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint()
        => new(FusedLrScheduleKind.NoamScaled,
            new[] { _scaledModelInvSqrt, _scaledWarmupTerm },
            System.Array.Empty<int>());
}

internal sealed class CosineLr : LrSchedule
{
    private readonly double _lrMax;
    private readonly double _lrMin;
    private readonly int _total;
    public CosineLr(double lrMax, int total, double lrMin)
    {
        if (total < 1) throw new ArgumentOutOfRangeException(nameof(total), "totalSteps must be >= 1.");
        _lrMax = lrMax; _lrMin = lrMin; _total = total;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public override double GetLr(int step)
    {
        // Clamp on the right: stepping past the schedule's end pins the lr at
        // lrMin instead of producing oscillation from cos extrapolation.
        int s = step < 1 ? 1 : step > _total ? _total : step;
        double progress = (s - 1) / (double)System.Math.Max(_total - 1, 1);
        double cos = 0.5 * (1.0 + System.Math.Cos(System.Math.PI * progress));
        return _lrMin + (_lrMax - _lrMin) * cos;
    }

    internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint()
        => new(FusedLrScheduleKind.Cosine, new[] { _lrMax, _lrMin }, new[] { _total });
}

internal sealed class OneCycleLr : LrSchedule
{
    private readonly double _lrMax;
    private readonly double _lrInitial;
    private readonly double _lrFinal;
    private readonly int _total;
    private readonly int _warmupEnd;
    public OneCycleLr(double lrMax, int total, double pctStart, double divFactor, double finalDivFactor)
    {
        if (total < 2) throw new ArgumentOutOfRangeException(nameof(total), "OneCycle needs at least 2 steps.");
        if (pctStart <= 0.0 || pctStart >= 1.0) throw new ArgumentOutOfRangeException(nameof(pctStart), "pctStart must be in (0, 1).");
        if (divFactor <= 0.0) throw new ArgumentOutOfRangeException(nameof(divFactor));
        if (finalDivFactor <= 0.0) throw new ArgumentOutOfRangeException(nameof(finalDivFactor));
        _lrMax = lrMax;
        _lrInitial = lrMax / divFactor;
        // PyTorch: min_lr = initial_lr / final_div_factor (i.e. lrMax /
        // (divFactor * finalDivFactor)) — NOT lrMax / finalDivFactor.
        // Anchoring the floor to lrMax leaves the schedule divFactor× too
        // high at the end. See docs.pytorch.org OneCycleLR reference.
        _lrFinal = _lrInitial / finalDivFactor;
        _total = total;
        _warmupEnd = System.Math.Max(1, (int)System.Math.Round(pctStart * total));
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public override double GetLr(int step)
    {
        int s = step < 1 ? 1 : step > _total ? _total : step;
        if (s <= _warmupEnd)
        {
            double t = (s - 1) / (double)System.Math.Max(_warmupEnd - 1, 1);
            return _lrInitial + (_lrMax - _lrInitial) * t;
        }
        double progress = (s - _warmupEnd) / (double)System.Math.Max(_total - _warmupEnd, 1);
        double cos = 0.5 * (1.0 + System.Math.Cos(System.Math.PI * progress));
        return _lrFinal + (_lrMax - _lrFinal) * cos;
    }

    internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint()
        => new(FusedLrScheduleKind.OneCycleResolved,
            new[] { _lrMax, _lrInitial, _lrFinal },
            new[] { _total, _warmupEnd });
}

internal sealed class ExponentialLr : LrSchedule
{
    private readonly double _lr0;
    private readonly double _gamma;
    public ExponentialLr(double lr0, double gamma)
    {
        if (gamma <= 0.0) throw new ArgumentOutOfRangeException(nameof(gamma), "gamma must be > 0.");
        _lr0 = lr0; _gamma = gamma;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public override double GetLr(int step) => _lr0 * System.Math.Pow(_gamma, System.Math.Max(0, step - 1));

    internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint()
        => new(FusedLrScheduleKind.Exponential, new[] { _lr0, _gamma }, System.Array.Empty<int>());
}

internal sealed class StepLrImpl : LrSchedule
{
    private readonly double _lr0;
    private readonly int _stepSize;
    private readonly double _gamma;
    public StepLrImpl(double lr0, int stepSize, double gamma)
    {
        if (stepSize < 1) throw new ArgumentOutOfRangeException(nameof(stepSize), "stepSize must be >= 1.");
        if (gamma <= 0.0) throw new ArgumentOutOfRangeException(nameof(gamma), "gamma must be > 0.");
        _lr0 = lr0; _stepSize = stepSize; _gamma = gamma;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public override double GetLr(int step) => _lr0 * System.Math.Pow(_gamma, System.Math.Max(0, step - 1) / _stepSize);

    internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint()
        => new(FusedLrScheduleKind.Step, new[] { _lr0, _gamma }, new[] { _stepSize });
}

internal sealed class CyclicLr : LrSchedule
{
    private readonly double _base;
    private readonly double _max;
    private readonly int _stepSize;
    public CyclicLr(double lrBase, double lrMax, int stepSize)
    {
        if (stepSize < 1) throw new ArgumentOutOfRangeException(nameof(stepSize), "stepSize must be >= 1.");
        _base = lrBase; _max = lrMax; _stepSize = stepSize;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public override double GetLr(int step)
    {
        // Triangular: ascend for stepSize, descend for stepSize, repeat.
        int s = System.Math.Max(0, step - 1);
        int period = 2 * _stepSize;
        int phase = s % period;
        double t = phase < _stepSize
            ? phase / (double)_stepSize
            : 1.0 - (phase - _stepSize) / (double)_stepSize;
        return _base + (_max - _base) * t;
    }

    internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint()
        => new(FusedLrScheduleKind.Cyclic, new[] { _base, _max }, new[] { _stepSize });
}

internal sealed class LinearWarmupCosineLr : LrSchedule
{
    private readonly double _lrMax;
    private readonly double _lrMin;
    private readonly int _warmup;
    private readonly int _total;
    public LinearWarmupCosineLr(double lrMax, int warmupSteps, int totalSteps, double lrMin)
    {
        if (warmupSteps < 0) throw new ArgumentOutOfRangeException(nameof(warmupSteps));
        if (totalSteps < warmupSteps + 1) throw new ArgumentOutOfRangeException(nameof(totalSteps), "totalSteps must exceed warmupSteps.");
        _lrMax = lrMax; _lrMin = lrMin; _warmup = warmupSteps; _total = totalSteps;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public override double GetLr(int step)
    {
        int s = step < 1 ? 1 : step > _total ? _total : step;
        if (_warmup > 0 && s <= _warmup)
            return _lrMax * s / (double)_warmup;
        // With warmupSteps == 0 the cosine half must start AT lrMax on
        // step 1 — same convention as bare Cosine schedule. Using
        // (s - _warmup) / (_total - _warmup) would give progress = 1/_total
        // at step 1 (slightly below lrMax) and lrMin at step _total with
        // _total == 1. (s-1)/(_total-1) is the right base.
        double progress = _warmup == 0
            ? (s - 1) / (double)System.Math.Max(_total - 1, 1)
            : (s - _warmup) / (double)System.Math.Max(_total - _warmup, 1);
        double cos = 0.5 * (1.0 + System.Math.Cos(System.Math.PI * progress));
        return _lrMin + (_lrMax - _lrMin) * cos;
    }

    internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint()
        => new(FusedLrScheduleKind.LinearWarmupCosine,
            new[] { _lrMax, _lrMin },
            new[] { _warmup, _total });
}

internal enum LinearWarmupSemantics
{
    Phased,
    LegacyEager
}

internal sealed class LinearWarmupLr : LrSchedule
{
    private readonly double _lrMax;
    private readonly int _warmupSteps;
    private readonly int _totalSteps;
    private readonly double _warmupInitLr;
    private readonly WarmupDecayMode _decayMode;
    private readonly double _endLr;
    private readonly LinearWarmupSemantics _semantics;

    public LinearWarmupLr(double lrMax, int warmupSteps, int totalSteps,
        double warmupInitLr, WarmupDecayMode decayMode, double endLr,
        LinearWarmupSemantics semantics = LinearWarmupSemantics.Phased)
    {
        if (warmupSteps < 0) throw new ArgumentOutOfRangeException(nameof(warmupSteps));
        if (!Enum.IsDefined(typeof(WarmupDecayMode), decayMode))
            throw new ArgumentOutOfRangeException(nameof(decayMode), decayMode, "Undefined warmup decay mode.");
        int normalizedTotalSteps = totalSteps > 0 ? totalSteps : warmupSteps;
        if (decayMode != WarmupDecayMode.Constant && normalizedTotalSteps < warmupSteps)
            throw new ArgumentOutOfRangeException(nameof(totalSteps),
                "totalSteps must be >= warmupSteps for decay modes.");
        _lrMax = lrMax;
        _warmupSteps = warmupSteps;
        _totalSteps = normalizedTotalSteps;
        _warmupInitLr = warmupInitLr;
        _decayMode = decayMode;
        _endLr = endLr;
        _semantics = semantics;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public override double GetLr(int step)
    {
        // The 1-indexed optimizer step maps to the eager scheduler's zero-indexed
        // completed-step count. The decay endpoint is a floor for the decay phase,
        // not for warmup: flooring the ramp can jump from warmupInitLr to endLr.
        if (step <= 1)
            return _semantics == LinearWarmupSemantics.LegacyEager || _warmupSteps > 0 ? _warmupInitLr : _lrMax;
        double raw = ComputeRaw(step - 1);
        if (_semantics == LinearWarmupSemantics.Phased && step - 1 < _warmupSteps) return raw;
        return raw > _endLr ? raw : _endLr;
    }

    // Mirror of LinearWarmupScheduler.ComputeLearningRate(step) with _baseLearningRate = lrMax.
    private double ComputeRaw(int t)
    {
        if (t < _warmupSteps)
        {
            if (_warmupSteps == 0) return _lrMax;
            return _warmupInitLr + (_lrMax - _warmupInitLr) * ((double)t / _warmupSteps);
        }
        if (_decayMode == WarmupDecayMode.Constant) return _lrMax;

        int decaySteps = _totalSteps - _warmupSteps;
        int decayStep = t - _warmupSteps;
        if (decayStep >= decaySteps) return _endLr;
        double progress = (double)decayStep / decaySteps;
        if (_decayMode == WarmupDecayMode.Linear)
            return _lrMax - (_lrMax - _endLr) * progress;
        double cos = (1.0 + System.Math.Cos(System.Math.PI * progress)) / 2.0;
        return _endLr + (_lrMax - _endLr) * cos;
    }

    // Was the ONE built-in schedule with no checkpoint capture, so a compiled plan using it lost its
    // schedule on resume (base default returns null → serialization rejects/drops it). Capture the full
    // parameter set (incl. warmupInitLr, endLr and the decay mode) so the restored LR sequence is
    // bit-identical. _totalSteps is already the ctor-normalized value.
    internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint()
        // Keep old kind 9 for restoring the original floored-warmup trajectory.
        => new(_semantics == LinearWarmupSemantics.LegacyEager
                ? FusedLrScheduleKind.LinearWarmupLegacyEagerDecay
                : FusedLrScheduleKind.LinearWarmupPhasedDecay,
            new[] { _lrMax, _warmupInitLr, _endLr },
            new[] { _warmupSteps, _totalSteps, (int)_decayMode });
}
