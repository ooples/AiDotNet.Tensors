namespace AiDotNet.Tensors.Engines.Compilation;

internal enum FusedLrScheduleKind
{
    Constant = 1,
    NoamScaled = 2,
    Cosine = 3,
    OneCycleResolved = 4,
    Exponential = 5,
    Step = 6,
    Cyclic = 7,
    LinearWarmupCosine = 8,
    LinearWarmupDecay = 9,
    LinearWarmupPhasedDecay = 10,
    LinearWarmupLegacyEagerDecay = 11,
    External = 12,
    // Kinds from 13 on are CompletedStepLr schedules, restored through their constructors.
    WarmupStableDecay = 13,
    Polynomial = 14,
    MultiStep = 15,
    TriStage = 16,
    NoamHoldAnnealing = 17,
    CosineWarmRestarts = 18,
    OneCycleWithAnneal = 19,
    CyclicRange = 20,
    Sequential = 21,
    CosineAnnealingHold = 22
}

internal sealed class FusedLrScheduleCheckpoint
{
    public FusedLrScheduleKind Kind { get; set; }
    public double[] Doubles { get; set; } = System.Array.Empty<double>();
    public int[] Ints { get; set; } = System.Array.Empty<int>();

    public FusedLrScheduleCheckpoint()
    {
    }

    public FusedLrScheduleCheckpoint(FusedLrScheduleKind kind, double[] doubles, int[] ints)
    {
        Kind = kind;
        Doubles = doubles;
        Ints = ints;
    }

    public LrSchedule ToSchedule() => ToSchedule(0);

    /// <summary>
    /// Restores the schedule. A family kind is built once, by its constructor, which is also its validation. Calling
    /// <see cref="Validate"/> first would build it twice per level, and so 2^depth times for nested Sequential children.
    /// </summary>
    /// <param name="depth">Sequential nesting level of this checkpoint (0 at the top).</param>
    internal LrSchedule ToSchedule(int depth)
    {
        ValidatePayload();
        // An external rate stays external, so the caller can keep setting it on the restored plan.
        if (Kind == FusedLrScheduleKind.External)
            return new ExternalLrSchedule(Doubles[0]);
        if (CompletedStepLr.IsFamilyKind(Kind))
            return CompletedStepLr.Restore(Kind, Doubles, Ints, depth);
        return new RestoredLrSchedule(Kind, Doubles, Ints);
    }

    /// <summary>
    /// Rejects an unknown <see cref="Kind"/> or a payload with too few Doubles/Ints for that kind,
    /// so a malformed checkpoint fails loudly at restore instead of throwing IndexOutOfRange deep
    /// inside <c>GetLr</c> mid-training (or silently restoring an invalid schedule).
    /// </summary>
    public void Validate()
    {
        ValidatePayload();
        if (CompletedStepLr.IsFamilyKind(Kind))
            CompletedStepLr.Restore(Kind, Doubles, Ints);   // the constructors' own validation
    }

    /// <summary>The kind, payload-size and finiteness checks, without building the schedule.</summary>
    private void ValidatePayload()
    {
        (int reqD, int reqI) = Kind switch
        {
            FusedLrScheduleKind.Constant => (1, 0),
            FusedLrScheduleKind.External => (1, 0),
            FusedLrScheduleKind.NoamScaled => (2, 0),
            FusedLrScheduleKind.Cosine => (2, 1),
            FusedLrScheduleKind.OneCycleResolved => (3, 2),
            FusedLrScheduleKind.Exponential => (2, 0),
            FusedLrScheduleKind.Step => (2, 1),
            FusedLrScheduleKind.Cyclic => (2, 1),
            FusedLrScheduleKind.LinearWarmupCosine => (2, 2),
            FusedLrScheduleKind.LinearWarmupDecay => (3, 3),
            FusedLrScheduleKind.LinearWarmupPhasedDecay => (3, 3),
            FusedLrScheduleKind.LinearWarmupLegacyEagerDecay => (3, 3),
            FusedLrScheduleKind.WarmupStableDecay => (2, 4),
            FusedLrScheduleKind.Polynomial => (3, 1),
            FusedLrScheduleKind.MultiStep => (3, 1),
            FusedLrScheduleKind.TriStage => (3, 3),
            FusedLrScheduleKind.NoamHoldAnnealing => (2, 2),
            FusedLrScheduleKind.CosineWarmRestarts => (2, 2),
            FusedLrScheduleKind.OneCycleWithAnneal => (4, 2),
            FusedLrScheduleKind.CyclicRange => (3, 3),
            FusedLrScheduleKind.Sequential => (0, 1),
            FusedLrScheduleKind.CosineAnnealingHold => (2, 1),
            _ => throw new System.IO.InvalidDataException(
                $"Unknown serialized LR schedule kind {(int)Kind}."),
        };
        if (Doubles.Length < reqD || Ints.Length < reqI)
            throw new System.IO.InvalidDataException(
                $"Serialized LR schedule kind {Kind} requires at least {reqD} double(s) and {reqI} int(s); " +
                $"got {Doubles.Length} double(s) and {Ints.Length} int(s).");
        // No schedule stores a non-finite sentinel, and a restored NaN or infinity would flow straight from
        // GetLr into the optimizer update and poison every parameter it touches.
        for (int i = 0; i < reqD; i++)
        {
            if (double.IsNaN(Doubles[i]) || double.IsInfinity(Doubles[i]))
                throw new System.IO.InvalidDataException(
                    $"Serialized LR schedule kind {Kind} contains a non-finite value at double {i}.");
        }
        if (Kind == FusedLrScheduleKind.External && Doubles[0] < 0.0)
            throw new System.IO.InvalidDataException("Serialized external learning rate is negative.");
        if ((Kind == FusedLrScheduleKind.LinearWarmupPhasedDecay || Kind == FusedLrScheduleKind.LinearWarmupLegacyEagerDecay)
            && (Ints[0] < 0 || !Enum.IsDefined(typeof(WarmupDecayMode), Ints[2])
                || (Ints[2] != (int)WarmupDecayMode.Constant && Ints[1] < Ints[0])))
            throw new System.IO.InvalidDataException("Serialized phased warmup has invalid steps or decay mode.");
        if (CompletedStepLr.IsFamilyKind(Kind))
        {
            foreach (double v in Doubles)
                if (double.IsNaN(v) || double.IsInfinity(v))
                    throw new System.IO.InvalidDataException($"Serialized LR schedule kind {Kind} has a non-finite value.");
        }
    }

    private sealed class RestoredLrSchedule : LrSchedule
    {
        private readonly FusedLrScheduleKind _kind;
        private readonly double[] _d;
        private readonly int[] _i;

        public RestoredLrSchedule(FusedLrScheduleKind kind, double[] doubles, int[] ints)
        {
            _kind = kind;
            _d = doubles;
            _i = ints;
        }

        public override double GetLr(int step)
        {
            int s = step < 1 ? 1 : step;
            return _kind switch
            {
                FusedLrScheduleKind.Constant => _d[0],
                FusedLrScheduleKind.NoamScaled => Noam(s),
                FusedLrScheduleKind.Cosine => Cosine(s),
                FusedLrScheduleKind.OneCycleResolved => OneCycle(s),
                FusedLrScheduleKind.Exponential => _d[0] * System.Math.Pow(_d[1], System.Math.Max(0, s - 1)),
                FusedLrScheduleKind.Step => _d[0] * System.Math.Pow(_d[1], System.Math.Max(0, s - 1) / _i[0]),
                FusedLrScheduleKind.Cyclic => Cyclic(s),
                FusedLrScheduleKind.LinearWarmupCosine => LinearWarmupCosine(s),
                FusedLrScheduleKind.LinearWarmupDecay => LinearWarmupDecay(s),
                FusedLrScheduleKind.LinearWarmupPhasedDecay => LinearWarmupPhasedDecay(s),
                FusedLrScheduleKind.LinearWarmupLegacyEagerDecay => s == 1 ? _d[1] : LinearWarmupDecay(s),
                _ => throw new NotSupportedException($"Unsupported serialized LR schedule kind '{_kind}'."),
            };
        }

        // Kind 9 preserves the historical floor DURING warmup, even after the
        // public factory is corrected. Existing saved runs must not change trajectory.
        // _d = [lrMax, warmupInitLr, endLr]; _i = [warmupSteps, totalSteps, decayMode].
        private double LinearWarmupDecay(int step)
        {
            double lrMax = _d[0], warmupInit = _d[1], endLr = _d[2];
            int warmup = _i[0];
            if (step <= 1) return warmup > 0 ? warmupInit : lrMax;
            double raw = LinearWarmupRaw(step - 1, lrMax, warmupInit, endLr, warmup, _i[1], (WarmupDecayMode)_i[2]);
            return raw > endLr ? raw : endLr;
        }

        private double LinearWarmupPhasedDecay(int step)
        {
            double lrMax = _d[0], warmupInit = _d[1], endLr = _d[2];
            int warmup = _i[0];
            if (step <= 1) return warmup > 0 ? warmupInit : lrMax;
            double raw = LinearWarmupRaw(step - 1, lrMax, warmupInit, endLr, warmup, _i[1], (WarmupDecayMode)_i[2]);
            if (step - 1 < warmup) return raw;
            return raw > endLr ? raw : endLr;
        }

        private static double LinearWarmupRaw(
            int t, double lrMax, double warmupInit, double endLr, int warmupSteps, int totalSteps, WarmupDecayMode mode)
        {
            if (t < warmupSteps)
            {
                if (warmupSteps == 0) return lrMax;
                return warmupInit + (lrMax - warmupInit) * ((double)t / warmupSteps);
            }
            if (mode == WarmupDecayMode.Constant) return lrMax;
            int decaySteps = totalSteps - warmupSteps;
            int decayStep = t - warmupSteps;
            if (decayStep >= decaySteps) return endLr;
            double progress = (double)decayStep / decaySteps;
            if (mode == WarmupDecayMode.Linear)
                return lrMax - (lrMax - endLr) * progress;
            double cos = (1.0 + System.Math.Cos(System.Math.PI * progress)) / 2.0;
            return endLr + (lrMax - endLr) * cos;
        }

        internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint()
            => new FusedLrScheduleCheckpoint(
                _kind,
                (double[])_d.Clone(),
                (int[])_i.Clone());

        private double Noam(int step)
        {
            double invSqrtBranch = _d[0] / System.Math.Sqrt(step);
            double warmupBranch = _d[1] * step;
            return System.Math.Min(invSqrtBranch, warmupBranch);
        }

        private double Cosine(int step)
        {
            int total = _i[0];
            int s = step > total ? total : step;
            double progress = (s - 1) / (double)System.Math.Max(total - 1, 1);
            double cos = 0.5 * (1.0 + System.Math.Cos(System.Math.PI * progress));
            return _d[1] + (_d[0] - _d[1]) * cos;
        }

        private double OneCycle(int step)
        {
            int total = _i[0];
            int warmupEnd = _i[1];
            int s = step > total ? total : step;
            if (s <= warmupEnd)
            {
                double t = (s - 1) / (double)System.Math.Max(warmupEnd - 1, 1);
                return _d[1] + (_d[0] - _d[1]) * t;
            }

            double progress = (s - warmupEnd) / (double)System.Math.Max(total - warmupEnd, 1);
            double cos = 0.5 * (1.0 + System.Math.Cos(System.Math.PI * progress));
            return _d[2] + (_d[0] - _d[2]) * cos;
        }

        private double Cyclic(int step)
        {
            int s = System.Math.Max(0, step - 1);
            int period = 2 * _i[0];
            int phase = s % period;
            double t = phase < _i[0]
                ? phase / (double)_i[0]
                : 1.0 - (phase - _i[0]) / (double)_i[0];
            return _d[0] + (_d[1] - _d[0]) * t;
        }

        private double LinearWarmupCosine(int step)
        {
            int warmup = _i[0];
            int total = _i[1];
            int s = step > total ? total : step;
            if (warmup > 0 && s <= warmup)
                return _d[0] * s / (double)warmup;

            double progress = warmup == 0
                ? (s - 1) / (double)System.Math.Max(total - 1, 1)
                : (s - warmup) / (double)System.Math.Max(total - warmup, 1);
            double cos = 0.5 * (1.0 + System.Math.Cos(System.Math.PI * progress));
            return _d[1] + (_d[0] - _d[1]) * cos;
        }
    }
}

internal sealed class FusedOptimizerCheckpoint
{
    public OptimizerType OptimizerType { get; set; }
    public bool IsGrouped { get; set; }
    public int OptimizerStep { get; set; }
    // Double, as the caller configured them: a double plan updates in double, and narrowing these to float made it
    // drift from eager training by the rounding of every hyperparameter (a float plan converts once, as before).
    public double Beta1 { get; set; }
    public double Beta2 { get; set; }
    public double Epsilon { get; set; }
    public double WeightDecay { get; set; }
    public FusedMomentStorageMode MomentStorageMode { get; set; }
    public int Int8MomentBlockSize { get; set; }
    public int Int8MinQuantizedLength { get; set; }
    public double MaxGradNorm { get; set; }

    /// <summary>The clip of each gradient on its own (<see cref="ICompiledTrainingPlanGradientClip"/>).</summary>
    public GradientClipKind GradientClipKind { get; set; }
    public double GradientClipLimit { get; set; }
    public FusedOptimizerExtras Extras { get; set; } = new FusedOptimizerExtras();
    public FusedLrScheduleCheckpoint[] Schedules { get; set; } = System.Array.Empty<FusedLrScheduleCheckpoint>();
    public int[]? ParamToGroup { get; set; }

    /// <summary>
    /// Per-group optimizer types, or null when every group runs <see cref="OptimizerType"/>.
    /// </summary>
    /// <remarks>
    /// Nullable so checkpoints written before per-group optimizers existed still load: absent means uniform,
    /// which is exactly what those older plans were. Restoring WITHOUT this would silently rebuild a
    /// heterogeneous plan as a uniform one — every group quietly switched to the fallback optimizer, mid-run,
    /// with no error.
    /// </remarks>
    public OptimizerType[]? GroupOptimizerTypes { get; set; }

    /// <summary>
    /// Per-group weight decay, or null when every group uses <see cref="WeightDecay"/>.
    /// </summary>
    public double[]? GroupWeightDecays { get; set; }

    public FusedOptimizerScalarCheckpoint Scalars { get; set; } = new FusedOptimizerScalarCheckpoint();
    public FusedLbfgsHistoryCheckpoint? LbfgsHistory { get; set; }

    /// <summary>The plan-wide state of a double plan's coupled optimizer; null for a float plan or any other optimizer.</summary>
    public FusedDoublePlanState? DoublePlan { get; set; }
    /// <summary>The immutable canonical active subspace of a coupled optimizer; null for separable methods.</summary>
    public bool[]? FixedActiveDomain { get; set; }
    public FusedOptimizerParameterCheckpoint[] Parameters { get; set; } = System.Array.Empty<FusedOptimizerParameterCheckpoint>();

    internal static bool RequiresFixedActiveDomain(OptimizerType type)
        => type is OptimizerType.LBFGS or OptimizerType.TrustRegion or OptimizerType.ConjugateGradient
            or OptimizerType.HypergradientSGD or OptimizerType.DAdaptationSGD or OptimizerType.ScheduleFreeSGD;
}

/// <summary>
/// The plan-wide state of a coupled optimizer (one that reduces over every parameter) in a double plan. The same type
/// serves the running plan and its checkpoint. A float plan keeps this state in float: see
/// <see cref="FusedOptimizerScalarCheckpoint"/> and <see cref="FusedLbfgsHistoryCheckpoint"/>.
/// </summary>
internal sealed class FusedDoublePlanState
{
    public double HypergradientAdjustment;
    public double DAdaptationEstimate;
    public double DAdaptationRAccum;
    public double ScheduleFreeWeightSum;
    public double CgPrevGradNorm2;

    // L-BFGS curvature history over the concatenated parameters; empty for the other optimizers.
    public double[][] S = System.Array.Empty<double[]>();
    public double[][] Y = System.Array.Empty<double[]>();
    public double[] Rho = System.Array.Empty<double>();
    public double[] PrevParam = System.Array.Empty<double>();
    public double[] PrevGrad = System.Array.Empty<double>();
    public int Count;
    public int Head;
    public bool HasPrev;
    public double GammaNum;
    public double GammaDen;

    // Scratch of one step, never saved.
    public double[] Q = System.Array.Empty<double>();
    public double[] Alpha = System.Array.Empty<double>();

    public void AllocateHistory(int memory, int width)
    {
        S = new double[memory][];
        Y = new double[memory][];
        for (int k = 0; k < memory; k++)
        {
            S[k] = new double[width];
            Y[k] = new double[width];
        }
        Rho = new double[memory];
        PrevParam = new double[width];
        PrevGrad = new double[width];
        AllocateScratch();
    }

    private void AllocateScratch()
    {
        Q = new double[PrevParam.Length];
        Alpha = new double[Rho.Length];
    }

    public FusedDoublePlanState Clone()
    {
        var copy = new FusedDoublePlanState();
        copy.CopyFrom(this);
        return copy;
    }

    public void CopyFrom(FusedDoublePlanState source)
    {
        HypergradientAdjustment = source.HypergradientAdjustment;
        DAdaptationEstimate = source.DAdaptationEstimate;
        DAdaptationRAccum = source.DAdaptationRAccum;
        ScheduleFreeWeightSum = source.ScheduleFreeWeightSum;
        CgPrevGradNorm2 = source.CgPrevGradNorm2;
        S = System.Array.ConvertAll(source.S, row => (double[])row.Clone());
        Y = System.Array.ConvertAll(source.Y, row => (double[])row.Clone());
        Rho = (double[])source.Rho.Clone();
        PrevParam = (double[])source.PrevParam.Clone();
        PrevGrad = (double[])source.PrevGrad.Clone();
        Count = source.Count;
        Head = source.Head;
        HasPrev = source.HasPrev;
        GammaNum = source.GammaNum;
        GammaDen = source.GammaDen;
        AllocateScratch();
    }
}

internal sealed class FusedLbfgsHistoryCheckpoint
{
    public float[][] S { get; set; } = System.Array.Empty<float[]>();
    public float[][] Y { get; set; } = System.Array.Empty<float[]>();
    public float[] Rho { get; set; } = System.Array.Empty<float>();
    public float[] PrevParam { get; set; } = System.Array.Empty<float>();
    public float[] PrevGrad { get; set; } = System.Array.Empty<float>();
    public int Count { get; set; }
    public int Head { get; set; }
    public bool HasPrev { get; set; }
    public float GammaNum { get; set; }
    public float GammaDen { get; set; }
}

internal sealed class FusedOptimizerScalarCheckpoint
{
    public float HypergradientAdjustment { get; set; }
    public float DAdaptationEstimate { get; set; }
    public float DAdaptationRAccum { get; set; }
    public float ScheduleFreeWeightSum { get; set; }

    /// <summary>
    /// Fletcher-Reeves' previous squared gradient norm, the denominator of beta.
    /// </summary>
    /// <remarks>
    /// Without it in the checkpoint, a restored conjugate-gradient plan computes beta against a zero
    /// denominator on its first step, falls back to steepest descent, and discards the conjugacy the
    /// method exists for — silently, since it still descends.
    /// </remarks>
    public float ConjugateGradientPrevGradNorm2 { get; set; }
}

internal sealed class FusedOptimizerParameterCheckpoint
{
    /// <summary>Accepted updates of this canonical parameter, distinct from the plan's scheduler step.</summary>
    public long AcceptedUpdates { get; set; }

    public float[]? MFloat { get; set; }
    public float[]? VFloat { get; set; }
    public float[]? VMaxFloat { get; set; }
    public double[]? MDouble { get; set; }
    public double[]? VDouble { get; set; }
    public double[]? VMaxDouble { get; set; }
    public ushort[]? MBFloat16 { get; set; }
    public ushort[]? VBFloat16 { get; set; }
    public byte[]? MQuantized { get; set; }
    public byte[]? VQuantized { get; set; }
    public double[]? MScales { get; set; }
    public double[]? VScales { get; set; }
}
