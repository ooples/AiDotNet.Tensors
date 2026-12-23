using System.Collections.Concurrent;
using System.Globalization;
using AiDotNet.Evolution;

namespace AiDotNet.Tensors.Helpers.Autotune;

/// <summary>An immutable, locally validated configuration activated for production dispatch.</summary>
public sealed class KernelTuningDeploymentSnapshot<TConfiguration>
    where TConfiguration : notnull
{
    /// <summary>Creates a validated snapshot for a custom tuning store or deployment workflow.</summary>
    public KernelTuningDeploymentSnapshot(
        KernelTuningIdentity identity,
        TConfiguration configuration,
        string genomeId,
        KernelTuningMeasurement measurement,
        string runStateHash,
        KernelTuningPairedEvidence promotionEvidence,
        KernelTuningEvidenceRole evidenceRole)
    {
        Identity = identity ?? throw new ArgumentNullException(nameof(identity));
        Configuration = configuration is null
            ? throw new ArgumentNullException(nameof(configuration))
            : configuration;
        GenomeId = string.IsNullOrWhiteSpace(genomeId)
            ? throw new ArgumentException("A canonical genome id is required.", nameof(genomeId))
            : genomeId;
        Measurement = measurement ?? throw new ArgumentNullException(nameof(measurement));
        RunStateHash = string.IsNullOrWhiteSpace(runStateHash)
            ? throw new ArgumentException("A source run-state hash is required.", nameof(runStateHash))
            : runStateHash;
        PromotionEvidence = promotionEvidence ?? throw new ArgumentNullException(nameof(promotionEvidence));
        if (!Enum.IsDefined(typeof(KernelTuningEvidenceRole), evidenceRole))
            throw new ArgumentOutOfRangeException(nameof(evidenceRole));
        KernelTimingStatistics expectedTiming = evidenceRole == KernelTuningEvidenceRole.Candidate
            ? promotionEvidence.CandidateTiming
            : promotionEvidence.IncumbentTiming;
        if (measurement.Timing.SampleCount != expectedTiming.SampleCount ||
            measurement.Timing.Median != expectedTiming.Median ||
            measurement.Timing.P95 != expectedTiming.P95)
        {
            throw new ArgumentException(
                "The deployment measurement must come from its selected side of the paired replay.",
                nameof(measurement));
        }
        EvidenceRole = evidenceRole;
    }

    /// <summary>Gets the exact kernel, device, shape, and protocol identity.</summary>
    public KernelTuningIdentity Identity { get; }
    /// <summary>Gets the typed launch configuration used by dispatch.</summary>
    public TConfiguration Configuration { get; }
    /// <summary>Gets the canonical configuration identity.</summary>
    public string GenomeId { get; }
    /// <summary>Gets the correctness-gated measurement that justified deployment.</summary>
    public KernelTuningMeasurement Measurement { get; }
    /// <summary>Gets the deterministic state hash of the selecting run, or the persisted source hash.</summary>
    public string RunStateHash { get; }
    /// <summary>Gets the sealed paired replay that qualified this active deployment or retained its incumbent.</summary>
    public KernelTuningPairedEvidence PromotionEvidence { get; }
    /// <summary>Gets which side of <see cref="PromotionEvidence"/> produced <see cref="Measurement"/>.</summary>
    public KernelTuningEvidenceRole EvidenceRole { get; }
}

/// <summary>Lock-free deployment handle for one pre-resolved tuning identity.</summary>
public sealed class KernelTuningDeployment<TConfiguration>
    where TConfiguration : notnull
{
    private readonly string _identityKey;
    private KernelTuningDeploymentSnapshot<TConfiguration>? _current;

    internal KernelTuningDeployment(KernelTuningIdentity identity)
    {
        _identityKey = (identity ?? throw new ArgumentNullException(nameof(identity))).StableKey;
    }

    /// <summary>Gets the current immutable snapshot through one volatile reference read.</summary>
    public KernelTuningDeploymentSnapshot<TConfiguration>? Current => Volatile.Read(ref _current);

    /// <summary>Reads the active typed configuration without file I/O, parsing, reflection, or evolution.</summary>
    public bool TryGet(out TConfiguration? configuration)
    {
        KernelTuningDeploymentSnapshot<TConfiguration>? snapshot = Volatile.Read(ref _current);
        if (snapshot is null)
        {
            configuration = default;
            return false;
        }
        configuration = snapshot.Configuration;
        return true;
    }

    /// <summary>Deactivates exactly the snapshot that failed a caller's runtime validation.</summary>
    /// <param name="expected">The snapshot observed by the failing operation, not a later read of <see cref="Current"/>.</param>
    /// <returns>True only when that exact snapshot was still active and has been removed.</returns>
    /// <remarks>
    /// Subsequent <see cref="TryGet"/> calls return false so dispatch can use its built-in safe fallback. An operation
    /// already using the snapshot is not interrupted. A stale rejection cannot remove a newer deployment, including
    /// a newly validated snapshot of the same genome. This is an in-memory action, not a persistent quarantine:
    /// hydration or a later tuning run may publish again. Stop those producers and invalidate their cache separately
    /// when a configuration must remain disabled across runs, or opt into
    /// <see cref="QuarantinedKernelTuningStore{TConfiguration}"/> and use the tuner's QuarantineAsync workflow.
    /// No I/O or model call occurs here.
    /// </remarks>
    public bool TryDeactivate(KernelTuningDeploymentSnapshot<TConfiguration> expected)
    {
        ValidateIdentity(expected);
        return ReferenceEquals(Interlocked.CompareExchange(ref _current, null, expected), expected);
    }

    internal void Publish(KernelTuningDeploymentSnapshot<TConfiguration> snapshot)
    {
        ValidateIdentity(snapshot);
        Volatile.Write(ref _current, snapshot);
    }

    internal bool TryPublishIfEmpty(KernelTuningDeploymentSnapshot<TConfiguration> snapshot)
    {
        ValidateIdentity(snapshot);
        return Interlocked.CompareExchange(ref _current, snapshot, null) is null;
    }

    internal bool TryReplace(KernelTuningDeploymentSnapshot<TConfiguration>? expected,
        KernelTuningDeploymentSnapshot<TConfiguration> snapshot)
    {
        ValidateIdentity(snapshot);
        return ReferenceEquals(Interlocked.CompareExchange(ref _current, snapshot, expected), expected);
    }

    private void ValidateIdentity(KernelTuningDeploymentSnapshot<TConfiguration> snapshot)
    {
        if (snapshot is null) throw new ArgumentNullException(nameof(snapshot));
        if (!string.Equals(snapshot.Identity.StableKey, _identityKey, StringComparison.Ordinal))
            throw new InvalidOperationException("A deployment handle cannot publish a different tuning identity.");
    }
}

/// <summary>
/// Resolves keyed deployment handles outside dispatch; each returned handle serves through one volatile read.
/// </summary>
public sealed class KernelTuningDeploymentRegistry<TConfiguration>
    where TConfiguration : notnull
{
    private readonly ConcurrentDictionary<string, KernelTuningDeployment<TConfiguration>> _deployments =
        new(StringComparer.Ordinal);

    /// <summary>Gets or creates the stable handle for an identity.</summary>
    public KernelTuningDeployment<TConfiguration> GetOrCreate(KernelTuningIdentity identity)
    {
        if (identity is null) throw new ArgumentNullException(nameof(identity));
        return _deployments.GetOrAdd(identity.StableKey, _ => new KernelTuningDeployment<TConfiguration>(identity));
    }
}

/// <summary>Typed persistence seam for deployed tuning winners.</summary>
public interface IKernelTuningStore<TConfiguration>
    where TConfiguration : notnull
{
    /// <summary>Loads and validates a winner for the exact identity.</summary>
    bool TryLoad(
        KernelTuningIdentity identity,
        IEvolutionGenomeCodec<TConfiguration> codec,
        out KernelTuningDeploymentSnapshot<TConfiguration>? snapshot);

    /// <summary>Persists an immutable winner. Cache failure must not invalidate the in-memory winner.</summary>
    bool TryStore(
        KernelTuningDeploymentSnapshot<TConfiguration> snapshot,
        IEvolutionGenomeCodec<TConfiguration> codec);
}

/// <summary>Adapter that confines the legacy string cache schema to a serialization boundary.</summary>
public sealed class AutotuneCacheKernelTuningStore<TConfiguration> : IKernelTuningStore<TConfiguration>
    where TConfiguration : notnull
{
    private const string Variant = "typed-evolution-v3";
    private const string IdentityKey = "identity";
    private const string CodecIdKey = "codec-id";
    private const string CodecVersionKey = "codec-version";
    private const string GenomePayloadKey = "genome-payload";
    private const string GenomeIdKey = "genome-id";
    private const string RunStateHashKey = "run-state-hash";
    private const string SampleCountKey = "sample-count";
    private const string P95MillisecondsKey = "p95-milliseconds";
    private const string WorkspaceBytesKey = "workspace-bytes";
    private const string OccupancyRatioKey = "occupancy-ratio";
    private const string RegistersPerThreadKey = "registers-per-thread";
    private const string CompileMillisecondsKey = "compile-milliseconds";
    private const string KernelLaunchCountKey = "kernel-launch-count";
    private const string ValidationScopeKey = "validation-scope";
    private const string OutputAbsoluteErrorKey = "output-absolute-error";
    private const string OutputRelativeErrorKey = "output-relative-error";
    private const string OutputAbsoluteToleranceKey = "output-absolute-tolerance";
    private const string OutputRelativeToleranceKey = "output-relative-tolerance";
    private const string GradientAbsoluteErrorKey = "gradient-absolute-error";
    private const string GradientRelativeErrorKey = "gradient-relative-error";
    private const string GradientAbsoluteToleranceKey = "gradient-absolute-tolerance";
    private const string GradientRelativeToleranceKey = "gradient-relative-tolerance";
    private const string WorkUnitsKey = "work-units-per-operation";
    private const string WorkUnitKey = "work-unit";
    private const string TimingScopeKey = "timing-scope";
    private const string WorkspaceStatusKey = "workspace-status";
    private const string OccupancyStatusKey = "occupancy-status";
    private const string RegistersStatusKey = "registers-status";
    private const string CompileStatusKey = "compile-status";
    private const string LaunchCountStatusKey = "launch-count-status";
    private const string EvidenceRoleKey = "evidence-role";
    private const string CalibratedNoiseRatioKey = "calibrated-noise-ratio";
    private const string CandidateSamplesKey = "candidate-samples-milliseconds";
    private const string IncumbentSamplesKey = "incumbent-samples-milliseconds";

    /// <inheritdoc />
    public bool TryLoad(
        KernelTuningIdentity identity,
        IEvolutionGenomeCodec<TConfiguration> codec,
        out KernelTuningDeploymentSnapshot<TConfiguration>? snapshot)
    {
        snapshot = null;
        if (identity is null || codec is null) return false;
        try
        {
            KernelChoice? choice = AutotuneCache.Lookup(CacheKernel(identity), identity.Shape);
            return TryDecode(identity, codec, choice, out snapshot);
        }
        catch { return false; }
    }

    internal static bool TryDecode(KernelTuningIdentity identity, IEvolutionGenomeCodec<TConfiguration> codec,
        KernelChoice? choice, out KernelTuningDeploymentSnapshot<TConfiguration>? snapshot)
    {
        snapshot = null;
        try
        {
            if (choice is null || !string.Equals(choice.Variant, Variant, StringComparison.Ordinal) ||
                choice.Parameters is null ||
                !TryGet(choice.Parameters, IdentityKey, out string persistedIdentity) ||
                !string.Equals(persistedIdentity, identity.StableKey, StringComparison.Ordinal) ||
                !TryGet(choice.Parameters, CodecIdKey, out string codecId) ||
                !string.Equals(codecId, codec.Id, StringComparison.Ordinal) ||
                !TryGet(choice.Parameters, CodecVersionKey, out string codecVersion) ||
                !string.Equals(codecVersion, codec.VersionHash, StringComparison.Ordinal) ||
                !TryGet(choice.Parameters, GenomePayloadKey, out string payload) ||
                !TryGet(choice.Parameters, GenomeIdKey, out string genomeId) ||
                !TryGet(choice.Parameters, RunStateHashKey, out string runStateHash) ||
                !TryInt(choice.Parameters, SampleCountKey, out int sampleCount) ||
                !TryDouble(choice.Parameters, P95MillisecondsKey, out double p95Ms) ||
                !TryLong(choice.Parameters, WorkspaceBytesKey, out long workspaceBytes) ||
                !TryDouble(choice.Parameters, OccupancyRatioKey, out double occupancy) ||
                !TryInt(choice.Parameters, RegistersPerThreadKey, out int registers) ||
                !TryDouble(choice.Parameters, CompileMillisecondsKey, out double compileMs) ||
                !TryInt(choice.Parameters, KernelLaunchCountKey, out int launches) ||
                !TryInt(choice.Parameters, ValidationScopeKey, out int scopeValue) ||
                !TryDouble(choice.Parameters, OutputAbsoluteErrorKey, out double outputAbs) ||
                !TryDouble(choice.Parameters, OutputRelativeErrorKey, out double outputRel) ||
                !TryDouble(choice.Parameters, OutputAbsoluteToleranceKey, out double outputAbsTol) ||
                !TryDouble(choice.Parameters, OutputRelativeToleranceKey, out double outputRelTol) ||
                !TryDouble(choice.Parameters, GradientAbsoluteErrorKey, out double gradientAbs) ||
                !TryDouble(choice.Parameters, GradientRelativeErrorKey, out double gradientRel) ||
                !TryDouble(choice.Parameters, GradientAbsoluteToleranceKey, out double gradientAbsTol) ||
                !TryDouble(choice.Parameters, GradientRelativeToleranceKey, out double gradientRelTol) ||
                !TryDouble(choice.Parameters, WorkUnitsKey, out double workUnits) ||
                !TryInt(choice.Parameters, WorkUnitKey, out int workUnitValue) ||
                !TryInt(choice.Parameters, TimingScopeKey, out int timingScopeValue) ||
                !TryInt(choice.Parameters, WorkspaceStatusKey, out int workspaceStatusValue) ||
                !TryInt(choice.Parameters, OccupancyStatusKey, out int occupancyStatusValue) ||
                !TryInt(choice.Parameters, RegistersStatusKey, out int registersStatusValue) ||
                !TryInt(choice.Parameters, CompileStatusKey, out int compileStatusValue) ||
                !TryInt(choice.Parameters, LaunchCountStatusKey, out int launchStatusValue) ||
                !TryInt(choice.Parameters, EvidenceRoleKey, out int evidenceRoleValue) ||
                !TryDouble(choice.Parameters, CalibratedNoiseRatioKey, out double calibratedNoiseRatio) ||
                !TryGet(choice.Parameters, CandidateSamplesKey, out string candidateSamplesRaw) ||
                !TryGet(choice.Parameters, IncumbentSamplesKey, out string incumbentSamplesRaw) ||
                !KernelTuningMeasurement.IsFinite(choice.MeasuredGflops) || choice.MeasuredGflops <= 0 ||
                !KernelTuningMeasurement.IsFinite(choice.MeasuredTimeMs) || choice.MeasuredTimeMs <= 0)
            {
                return false;
            }

            TConfiguration configuration = codec.Deserialize(payload);
            if (configuration is null) return false;
            string? canonicalPayload = codec.Serialize(configuration);
            if (canonicalPayload is null ||
                !string.Equals(canonicalPayload, payload, StringComparison.Ordinal) ||
                !string.Equals(EvolutionHash.Compute(payload), genomeId, StringComparison.Ordinal))
            {
                return false;
            }

            TimeSpan[] candidateSamples = ParseSamples(candidateSamplesRaw);
            TimeSpan[] incumbentSamples = ParseSamples(incumbentSamplesRaw);
            if (candidateSamples.Length != incumbentSamples.Length) return false;
            var pairedSamples = new KernelTuningPairedSample[candidateSamples.Length];
            for (int i = 0; i < pairedSamples.Length; i++)
                pairedSamples[i] = new KernelTuningPairedSample(candidateSamples[i], incumbentSamples[i]);
            var evidence = new KernelTuningPairedEvidence(pairedSamples, calibratedNoiseRatio);
            var evidenceRole = (KernelTuningEvidenceRole)evidenceRoleValue;
            KernelTimingStatistics timing = evidenceRole switch
            {
                KernelTuningEvidenceRole.Candidate => evidence.CandidateTiming,
                KernelTuningEvidenceRole.Incumbent => evidence.IncumbentTiming,
                _ => throw new InvalidDataException("The persisted evidence role is invalid.")
            };
            if (timing.SampleCount != sampleCount ||
                timing.Median.TotalMilliseconds != choice.MeasuredTimeMs ||
                timing.P95.TotalMilliseconds != p95Ms)
            {
                return false;
            }
            var resources = new KernelTuningResourceUsage(
                ResourceMetric((KernelTuningResourceMetricStatus)workspaceStatusValue, workspaceBytes),
                ResourceMetric((KernelTuningResourceMetricStatus)occupancyStatusValue, occupancy),
                ResourceMetric((KernelTuningResourceMetricStatus)registersStatusValue, registers),
                ResourceMetric(
                    (KernelTuningResourceMetricStatus)compileStatusValue,
                    KernelTuningDuration.FromMilliseconds(compileMs)),
                ResourceMetric((KernelTuningResourceMetricStatus)launchStatusValue, launches));
            var correctness = new KernelTuningCorrectnessEvidence(
                (KernelTuningValidationScope)scopeValue,
                outputAbs, outputRel, outputAbsTol, outputRelTol,
                gradientAbs, gradientRel, gradientAbsTol, gradientRelTol);
            var measurement = new KernelTuningMeasurement(
                new KernelTuningWorkload(workUnits, (KernelTuningWorkUnit)workUnitValue),
                (KernelTuningTimingScope)timingScopeValue,
                timing,
                resources,
                correctness);
            if (measurement.BillionsOfWorkUnitsPerSecond != choice.MeasuredGflops) return false;
            snapshot = new KernelTuningDeploymentSnapshot<TConfiguration>(
                identity,
                configuration,
                genomeId,
                measurement,
                runStateHash,
                evidence,
                evidenceRole);
            return true;
        }
        catch
        {
            snapshot = null;
            return false;
        }
    }

    /// <inheritdoc />
    public bool TryStore(
        KernelTuningDeploymentSnapshot<TConfiguration> snapshot,
        IEvolutionGenomeCodec<TConfiguration> codec)
    {
        KernelChoice choice = Encode(snapshot, codec);
        return AutotuneCache.TryStore(CacheKernel(snapshot.Identity), snapshot.Identity.Shape, choice);
    }

    internal static KernelChoice Encode(KernelTuningDeploymentSnapshot<TConfiguration> snapshot,
        IEvolutionGenomeCodec<TConfiguration> codec)
    {
        if (snapshot is null) throw new ArgumentNullException(nameof(snapshot));
        if (codec is null) throw new ArgumentNullException(nameof(codec));
        KernelTuningMeasurement measurement = snapshot.Measurement;
        KernelTuningCorrectnessEvidence correctness = measurement.Correctness;
        KernelTuningResourceUsage resources = measurement.Resources;
        string? genomePayload = codec.Serialize(snapshot.Configuration);
        if (genomePayload is null)
            throw new InvalidOperationException("The kernel configuration codec returned a null payload.");
        var parameters = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [IdentityKey] = snapshot.Identity.StableKey,
            [CodecIdKey] = codec.Id,
            [CodecVersionKey] = codec.VersionHash,
            [GenomePayloadKey] = genomePayload,
            [GenomeIdKey] = snapshot.GenomeId,
            [RunStateHashKey] = snapshot.RunStateHash,
            [SampleCountKey] = Format(measurement.Timing.SampleCount),
            [P95MillisecondsKey] = Format(measurement.Timing.P95.TotalMilliseconds),
            [WorkspaceStatusKey] = Format((int)resources.WorkspaceBytesMetric.Status),
            [OccupancyStatusKey] = Format((int)resources.OccupancyRatioMetric.Status),
            [RegistersStatusKey] = Format((int)resources.RegistersPerThreadMetric.Status),
            [CompileStatusKey] = Format((int)resources.CompileTimeMetric.Status),
            [LaunchCountStatusKey] = Format((int)resources.KernelLaunchCountMetric.Status),
            [ValidationScopeKey] = Format((int)correctness.Scope),
            [OutputAbsoluteErrorKey] = Format(correctness.OutputAbsoluteError),
            [OutputRelativeErrorKey] = Format(correctness.OutputRelativeError),
            [OutputAbsoluteToleranceKey] = Format(correctness.OutputAbsoluteTolerance),
            [OutputRelativeToleranceKey] = Format(correctness.OutputRelativeTolerance),
            [GradientAbsoluteErrorKey] = Format(correctness.GradientAbsoluteError),
            [GradientRelativeErrorKey] = Format(correctness.GradientRelativeError),
            [GradientAbsoluteToleranceKey] = Format(correctness.GradientAbsoluteTolerance),
            [GradientRelativeToleranceKey] = Format(correctness.GradientRelativeTolerance),
            [WorkUnitsKey] = Format(measurement.Workload.UnitsPerOperation),
            [WorkUnitKey] = Format((int)measurement.Workload.Unit),
            [TimingScopeKey] = Format((int)measurement.TimingScope),
            [EvidenceRoleKey] = Format((int)snapshot.EvidenceRole),
            [CalibratedNoiseRatioKey] = Format(snapshot.PromotionEvidence.CalibratedNoiseRatio),
            [CandidateSamplesKey] = FormatPairedSamples(snapshot.PromotionEvidence.Samples, useCandidate: true),
            [IncumbentSamplesKey] = FormatPairedSamples(snapshot.PromotionEvidence.Samples, useCandidate: false)
        };
        AddMetric(parameters, WorkspaceBytesKey, resources.WorkspaceBytesMetric, Format);
        AddMetric(parameters, OccupancyRatioKey, resources.OccupancyRatioMetric, Format);
        AddMetric(parameters, RegistersPerThreadKey, resources.RegistersPerThreadMetric, Format);
        AddMetric(parameters, CompileMillisecondsKey, resources.CompileTimeMetric,
            value => Format(value.TotalMilliseconds));
        AddMetric(parameters, KernelLaunchCountKey, resources.KernelLaunchCountMetric, Format);
        if (!string.Equals(EvolutionHash.Compute(parameters[GenomePayloadKey]), snapshot.GenomeId, StringComparison.Ordinal))
            throw new InvalidOperationException("The snapshot genome id does not match its canonical payload.");

        return new KernelChoice
            {
                Variant = Variant,
                Parameters = parameters,
                MeasuredGflops = measurement.BillionsOfWorkUnitsPerSecond,
                MeasuredTimeMs = measurement.Timing.Median.TotalMilliseconds
            };
    }

    private static KernelTuningResourceMetric<T> ResourceMetric<T>(
        KernelTuningResourceMetricStatus status,
        T value)
        where T : struct => status switch
        {
            KernelTuningResourceMetricStatus.Measured => KernelTuningResourceMetric<T>.Measured(value),
            KernelTuningResourceMetricStatus.Estimated => KernelTuningResourceMetric<T>.Estimated(value),
            KernelTuningResourceMetricStatus.NotApplicable => KernelTuningResourceMetric<T>.NotApplicable(),
            KernelTuningResourceMetricStatus.Unavailable => KernelTuningResourceMetric<T>.Unavailable(),
            _ => throw new InvalidDataException("The persisted resource metric status is invalid.")
        };

    private static void AddMetric<T>(
        IDictionary<string, string> target,
        string key,
        KernelTuningResourceMetric<T> metric,
        Func<T, string> format)
        where T : struct
    {
        if (metric.TryGetValue(out T value)) target.Add(key, format(value));
        else target.Add(key, "0");
    }

    private static string FormatPairedSamples(IReadOnlyList<KernelTuningPairedSample> samples, bool useCandidate)
    {
        if (samples.Count == 0) return string.Empty;
        var sb = new System.Text.StringBuilder(samples.Count * 12);
        for (int i = 0; i < samples.Count; i++)
        {
            if (i > 0) sb.Append(',');
            var span = useCandidate ? samples[i].Candidate : samples[i].Incumbent;
            sb.Append(Format(span.TotalMilliseconds));
        }
        return sb.ToString();
    }

    private static TimeSpan[] ParseSamples(string value)
    {
        string[] fields = value.Split(',');
        if (fields.Length < KernelTuningPairedEvidence.MinimumSampleCount)
            throw new InvalidDataException("Persisted finalist evidence has too few samples.");
        var samples = new TimeSpan[fields.Length];
        for (int i = 0; i < fields.Length; i++)
        {
            if (!double.TryParse(fields[i], NumberStyles.Float, CultureInfo.InvariantCulture, out double milliseconds) ||
                !KernelTuningMeasurement.IsFinite(milliseconds) || milliseconds <= 0)
            {
                throw new InvalidDataException("Persisted finalist evidence contains an invalid sample.");
            }
            samples[i] = KernelTuningDuration.FromMilliseconds(milliseconds);
        }
        return samples;
    }

    private static KernelId CacheKernel(KernelTuningIdentity identity) => new(
        identity.Kernel.Category,
        string.Concat("typed-evolution-", identity.StableKey));

    private static bool TryGet(IReadOnlyDictionary<string, string> values, string key, out string value)
    {
        if (values.TryGetValue(key, out string? candidate) && !string.IsNullOrWhiteSpace(candidate))
        {
            value = candidate;
            return true;
        }

        value = string.Empty;
        return false;
    }

    private static bool TryInt(IReadOnlyDictionary<string, string> values, string key, out int value)
    {
        value = default;
        return values.TryGetValue(key, out string? raw) &&
               int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out value);
    }

    private static bool TryLong(IReadOnlyDictionary<string, string> values, string key, out long value)
    {
        value = default;
        return values.TryGetValue(key, out string? raw) &&
               long.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out value);
    }

    private static bool TryDouble(IReadOnlyDictionary<string, string> values, string key, out double value)
    {
        value = default;
        return values.TryGetValue(key, out string? raw) &&
               double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out value);
    }

    private static string Format(int value) => value.ToString(CultureInfo.InvariantCulture);
    private static string Format(long value) => value.ToString(CultureInfo.InvariantCulture);
    private static string Format(double value) => value.ToString("R", CultureInfo.InvariantCulture);
}

internal static class KernelTuningCoordinator
{
    private static readonly ConcurrentDictionary<string, SemaphoreSlim> Gates = new(StringComparer.Ordinal);

    internal static async ValueTask<IDisposable> EnterAsync(
        KernelTuningDeviceFingerprint device,
        CancellationToken cancellationToken)
    {
        SemaphoreSlim gate = Gates.GetOrAdd(device.LocalKey, _ => new SemaphoreSlim(1, 1));
        await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        return new Lease(gate);
    }

    private sealed class Lease : IDisposable
    {
        private SemaphoreSlim? _gate;
        internal Lease(SemaphoreSlim gate) => _gate = gate;
        public void Dispose() => Interlocked.Exchange(ref _gate, null)?.Release();
    }
}

/// <summary>Admission gate required before background tuning may consume device capacity.</summary>
public interface IKernelTuningIdleGate
{
    /// <summary>Waits until the target device is safe for background tuning.</summary>
    ValueTask WaitUntilIdleAsync(KernelTuningIdentity identity, CancellationToken cancellationToken = default);
}
