// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.IO;
using System.Threading;

namespace AiDotNet.Tensors.Licensing;

/// <summary>
/// Centralised enforcement point for AiDotNet.Tensors persistence
/// operations. Every public read/write of a tensor file format
/// (<c>GgufReader</c>, <c>SafetensorsReader/Writer</c>, pickle / .pt
/// reader, sharded checkpoint loader) must call through one of the
/// <c>EnforceBefore*</c> methods so the same gate covers every entry
/// point.
/// </summary>
/// <remarks>
/// <para><b>How licensing flows:</b></para>
/// <list type="number">
///   <item><description>The user provides a key string via env var
///   <c>AIDOTNET_LICENSE_KEY</c>, the file
///   <c>~/.aidotnet/license.key</c>, or
///   <see cref="SetActiveLicenseKey"/>.</description></item>
///   <item><description>On the first persistence op, the guard
///   resolves the key, hits the licensing server (cached for the
///   offline-grace window), and checks the returned capability set
///   includes <c>tensors:save</c> / <c>tensors:load</c>.</description></item>
///   <item><description>If no key is configured, the guard falls back
///   to <see cref="TrialState"/> — the user gets the default trial
///   budget (50 ops or 30 days). After the budget is exhausted, the
///   guard throws <see cref="LicenseRequiredException"/>.</description></item>
///   <item><description>Upstream <c>AiDotNet</c> wraps its own
///   persistence calls in <see cref="InternalOperation"/> so the
///   tensor guard's counter doesn't double-tick when both layers are
///   in the same call stack.</description></item>
/// </list>
/// <para><b>Thread safety:</b></para>
/// <para>
/// Every mutable piece of state — the active key, the
/// internal-operation depth, the test trial-file override — is held
/// in <see cref="AsyncLocal{T}"/> rather than <c>[ThreadStatic]</c>.
/// An <c>await</c> inside a guarded scope frequently resumes on a
/// different thread-pool thread; thread-static state would fall away
/// on the continuation, so the guard would either fire on a call
/// that should have been suppressed or miss a call that should have
/// been counted. <see cref="AsyncLocal{T}"/> flows with the logical
/// call context.
/// </para>
/// </remarks>
public static class PersistenceGuard
{
    // Capability strings used by the guard. The licensing server is
    // expected to attach these to a key when the user's tier covers
    // them.
    public const string CapabilitySave = "tensors:save";
    public const string CapabilityLoad = "tensors:load";
    public const string CapabilitySerialize = "tensors:save";
    public const string CapabilityDeserialize = "tensors:load";

    // ─── Active license key ────────────────────────────────────────

    private static readonly AsyncLocal<AiDotNetTensorsLicenseKey?> _activeKey = new();
    private static readonly AsyncLocal<bool> _testConfiguredLicenseSourcesSuppressed = new();

    /// <summary>
    /// Sets the active license key for the current logical call
    /// context. Returns an <see cref="IDisposable"/> that restores
    /// the prior key on disposal, so nested scopes compose cleanly.
    /// Upstream <c>AiDotNet</c>'s <c>AiModelBuilder</c> calls this at
    /// the start of <c>BuildAsync</c> to flow its license into the
    /// tensor layer; standalone tensor users call it once at startup
    /// (or rely on the env-var/file fallback).
    /// </summary>
    public static IDisposable SetActiveLicenseKey(AiDotNetTensorsLicenseKey? key)
    {
        var prev = _activeKey.Value;
        _activeKey.Value = key;
        return new ActiveKeyScope(prev);
    }

    private sealed class ActiveKeyScope : IDisposable
    {
        private readonly AiDotNetTensorsLicenseKey? _previous;
        public ActiveKeyScope(AiDotNetTensorsLicenseKey? prev) { _previous = prev; }
        public void Dispose() => _activeKey.Value = _previous;
    }

    // ─── Internal-operation suppression ────────────────────────────

    private static readonly AsyncLocal<int> _internalDepth = new();

    /// <summary>
    /// Increments the internal-operation counter for the current
    /// logical call context. While the returned scope is active,
    /// every <c>EnforceBefore*</c> call is a no-op — used by upstream
    /// <c>AiDotNet</c> when its own <c>ModelPersistenceGuard</c> has
    /// already enforced and the tensor guard would otherwise
    /// double-count. Supports nesting; only the outermost dispose
    /// re-enables enforcement.
    /// </summary>
    public static IDisposable InternalOperation()
    {
        _internalDepth.Value++;
        return new InternalOperationScope();
    }

    private sealed class InternalOperationScope : IDisposable
    {
        private bool _disposed;
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _internalDepth.Value = Math.Max(0, _internalDepth.Value - 1);
        }
    }

    // ─── Test-only trial file override ─────────────────────────────

    private static readonly AsyncLocal<string?> _trialFilePathOverride = new();

    /// <summary>
    /// Test hook — overrides the trial-state file path for the
    /// current logical call context so test runs don't mutate the
    /// developer's <c>~/.aidotnet/tensors-trial.json</c>. Configured
    /// environment/file license sources are suppressed for the same scope so
    /// the requested trial path is actually exercised; an explicit key from
    /// <see cref="SetActiveLicenseKey"/> still takes precedence. Pass
    /// <c>null</c> to clear an existing path override.
    /// </summary>
    /// <remarks>
    /// <c>internal</c> on purpose — exposed only via the test project's
    /// <c>InternalsVisibleTo</c> entry. Making this <c>public</c> would
    /// hand every consumer a one-line trial-tracking bypass: redirect
    /// the override to a fresh temp file before each operation and the
    /// counter never accumulates against the real trial.json.
    /// </remarks>
    internal static IDisposable SetTestTrialFilePathOverride(string? path)
    {
        var previousPath = _trialFilePathOverride.Value;
        bool previousConfiguredSourcesSuppressed = _testConfiguredLicenseSourcesSuppressed.Value;
        _trialFilePathOverride.Value = path;
        _testConfiguredLicenseSourcesSuppressed.Value = path is not null;
        return new TrialPathScope(previousPath, previousConfiguredSourcesSuppressed);
    }

    private sealed class TrialPathScope : IDisposable
    {
        private readonly string? _previousPath;
        private readonly bool _previousConfiguredSourcesSuppressed;
        private bool _disposed;

        public TrialPathScope(string? previousPath, bool previousConfiguredSourcesSuppressed)
        {
            _previousPath = previousPath;
            _previousConfiguredSourcesSuppressed = previousConfiguredSourcesSuppressed;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _trialFilePathOverride.Value = _previousPath;
            _testConfiguredLicenseSourcesSuppressed.Value = _previousConfiguredSourcesSuppressed;
        }
    }

    // ─── Shared validator cache ────────────────────────────────────
    //
    // Validating the key on every persistence op would re-run online
    // checks (or at minimum re-parse env-var / disk on every call).
    // Cache by key string so repeated saves with the same key reuse
    // the validator instance — which itself caches the network result
    // for the offline-grace window.

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, LicenseValidator> _validators = new();
    private static LicenseValidator GetValidator(AiDotNetTensorsLicenseKey key)
        => _validators.GetOrAdd(key.Key, _ => new LicenseValidator(key));

    // ─── Signed-entitlement cache ──────────────────────────────────
    //
    // The offline entitlement is resolved from env/disk and RSA-verified once
    // per process (it's effectively constant for a run, and re-verifying the
    // signature on every persistence op would be wasteful). null sentinel ==
    // "no entitlement configured"; a verified EntitlementResult is cached so
    // repeated ops reuse it.
    private static readonly object _entitlementLock = new();
    private static bool _entitlementResolved;
    private static EntitlementResult? _entitlement;

    private static EntitlementResult? GetCachedEntitlement()
    {
        lock (_entitlementLock)
        {
            if (!_entitlementResolved)
            {
                _entitlement = SignedEntitlement.TryVerifyConfigured();
                _entitlementResolved = true;
            }
            return _entitlement;
        }
    }

    // ─── aidn2 (Ed25519) offline-token resolution ──────────────────
    //
    // Additive to the RSA SignedEntitlement path: an aidn2. token grants its SIGNED capabilities when it
    // verifies Active offline against the embedded Ed25519 public key. Positive-grant-only and NEVER
    // hard-fails (absence/failure falls through to RSA/key/trial).
    //
    // Re-verified on EVERY enforcement (NO process-lifetime cache): a token that later expires or is revoked
    // must stop granting, and a token freshly minted by the background refresh must start granting without a
    // process restart. Verification is fully offline (signature + CRL + exp) and persistence ops are
    // low-frequency, so re-verifying per op is cheap enough.
    //
    // Explicit active-key precedence (SetActiveLicenseKey / AsyncLocal) is honoured: when a key is explicitly
    // selected, ONLY that exact token is eligible for the aidn2 grant — an unrelated cached disk/env token
    // must never authorise on behalf of an explicitly-selected (possibly invalid/revoked) key. The global
    // env/disk aidn2 sources are consulted ONLY when no key is explicitly selected.
    private static EntitlementResult? ResolveAidn2Entitlement()
    {
        var now = DateTimeOffset.UtcNow;

        if (_activeKey.Value is { } explicitKey)
        {
            // A key was explicitly selected. Only an aidn2-format explicit token can grant here; verify
            // EXACTLY it. A non-aidn2 explicit key is evaluated by the key path below, and an invalid/revoked
            // explicit aidn2 token yields no grant (it must NOT be bypassed by a cached disk/env token).
            string? k = explicitKey.Key?.Trim();
            if (k is not null && AsymmetricEntitlementVerifier.IsAsymmetricKeyFormat(k))
            {
                var r = AsymmetricEntitlementVerifier.Verify(k, now);
                return r.IsValid ? r : null;
            }
            return null;
        }

        // No explicit key selected → resolve from the configured env/disk sources (re-read + re-verified
        // each call so expiry/revocation and freshly-minted tokens take effect immediately).
        if (_testConfiguredLicenseSourcesSuppressed.Value) return null;
        return AsymmetricEntitlementVerifier.TryVerifyConfigured();
    }

    // The process's one "validation pending" allowance during a network outage: 1 once consumed. The first
    // ValidationPending result is allowed (lets users on a flaky network bootstrap into the offline-grace window),
    // but later pending results are rejected -- the validator caches a pending result for the full grace period, so
    // without this cap a user with persistent network failure would get unlimited free operations. The allowance is
    // per process, not per key string: per key, every fabricated well-formed key string earned one more operation.
    //
    // Reset whenever validation reaches Active, so a transient network blip followed by a successful re-check
    // restores the allowance for the next outage. Deliberate offline mode never consumes it: it is denied outright.
    private static int _pendingAllowanceConsumed;

    // Single-process gate around the trial state's read-check-increment-
    // write sequence. Without this, two concurrent EnforceCore calls can
    // each load the same on-disk operationsConsumed value, both see the
    // pre-tick count, both write back count+1, and the second write
    // silently overwrites the first — losing increments and letting
    // users exceed the operation cap.
    //
    // This is process-local. Multi-process safety would need
    // OS-level file locking inside TrialState.Load/Save; persistence
    // I/O is intentionally low-frequency (Save / Load / Serialize /
    // Deserialize entry points) so a per-process lock is the right
    // grain — matches upstream's ModelPersistenceGuard pattern.
    //
    // Guarded out in enterprise builds where EnforceCore (its only consumer)
    // is compiled out, so the field doesn't dangle unused there.
#if !AIDOTNET_DISABLE_LICENSE_GUARD
    private static readonly object _trialStateGate = new();
#endif

    // ─── Enforcement entry points ──────────────────────────────────

    /// <summary>
    /// Enforces licensing before a save operation (write a tensor or
    /// state-dict to a file).
    /// </summary>
    public static void EnforceBeforeSave() => EnforceCore(CapabilitySave, "save");

    /// <summary>
    /// Enforces licensing before a load operation (read a tensor or
    /// state-dict from a file).
    /// </summary>
    public static void EnforceBeforeLoad() => EnforceCore(CapabilityLoad, "load");

    /// <summary>
    /// Enforces licensing before a Serialize call. Same gate as
    /// <see cref="EnforceBeforeSave"/> — kept as a separate method so
    /// callers express intent.
    /// </summary>
    public static void EnforceBeforeSerialize() => EnforceCore(CapabilitySerialize, "serialize");

    /// <summary>
    /// Enforces licensing before a Deserialize call. Same gate as
    /// <see cref="EnforceBeforeLoad"/>.
    /// </summary>
    public static void EnforceBeforeDeserialize() => EnforceCore(CapabilityDeserialize, "deserialize");

    private static void EnforceCore(string requiredCapability, string operationLabel)
    {
#if AIDOTNET_DISABLE_LICENSE_GUARD
        // ENTERPRISE BUILDS ONLY. The AIDOTNET_DISABLE_LICENSE_GUARD compile
        // constant can only be defined by a build that passed the RSA-verified
        // enterprise-license gate (build/AiDotNet.Tensors.Enterprise.targets) —
        // entitlement is already proven at build time, so the runtime guard is
        // compiled out: persistence runs with no trial counter and no online
        // license check (the behaviour air-gapped / federal customers require).
        //
        // For EVERY non-enterprise build the constant is absent, the whole body
        // below is compiled in unchanged, and the trial/OSS/standard-license
        // enforcement path is completely unaffected.
        _ = requiredCapability;
        _ = operationLabel;
        return;
#else
        // Suppressed under InternalOperation — upstream AiDotNet
        // already enforced before delegating to us.
        if (_internalDepth.Value > 0) return;

        // ── Offline, Ed25519-signed aidn2 token (machine-bound offline grant) ───
        // ADDITIVE / positive-grant-only: a machine-bound aidn2. token (from AIDOTNET_LICENSE_KEY or a
        // main-SDK-minted ~/.aidotnet/offline-*.token) that verifies Active offline and carries the
        // required capability authorises the op with no network call and no trial tick. Checked BEFORE the
        // RSA entitlement/key/trial paths so a valid offline token wins regardless of RSA placeholder
        // state. Unlike the RSA entitlement below, a NON-granting/absent aidn2 result is NOT a hard failure
        // — it simply falls through (a genuinely forged aidn2 token yields no grant here and, if it was in
        // AIDOTNET_LICENSE_KEY, is then rejected by the invalid-key path exactly as before).
        var aidn2 = ResolveAidn2Entitlement();
        if (aidn2 is not null && aidn2.IsValid && aidn2.HasCapability(requiredCapability))
            return;

        // ── Offline, RSA-signed entitlement (strongest trust anchor) ───
        // Checked FIRST. A signed entitlement is verified with an embedded
        // public key entirely offline, so — unlike the online key path — it
        // can't be defeated by spoofing/MITM'ing the license server. A valid
        // entitlement that grants the capability authorises the op with no
        // network call and no trial tick. A present-but-INVALID token is a
        // hard failure: we must NOT silently fall through to the trial path,
        // or a tampered/forged token would just degrade to free trial ops.
        // Absent (the default) → null → fall through unchanged.
        var entitlement = _testConfiguredLicenseSourcesSuppressed.Value ? null : GetCachedEntitlement();
        if (entitlement is not null)
        {
            if (entitlement.IsValid && entitlement.HasCapability(requiredCapability))
                return;
            if (entitlement.IsValid)
                throw new LicenseRequiredException(
                    $"Signed entitlement does not grant the '{requiredCapability}' capability " +
                    $"required for tensor {operationLabel}.",
                    trialDaysElapsed: null, operationsPerformed: null,
                    keyStatus: LicenseKeyStatus.CapabilityMissing,
                    requiredCapability: requiredCapability);
            // Tamper-EVIDENCE: a token is present but failed signature/marker/
            // expiry verification — i.e. it was forged, corrupted, or tampered.
            // Emit an audit trace so the attempt is recorded even if an upstream
            // caller swallows the exception. (This is evidence, not prevention —
            // see the SECURITY doc on why self-protection in managed code can't
            // be absolute.)
            System.Diagnostics.Trace.TraceWarning(
                "AiDotNet.Tensors SECURITY: a signed entitlement was presented but FAILED verification (" +
                (entitlement.Message ?? "no detail") + "). Possible forged/tampered license token.");
            throw new LicenseRequiredException(
                "Signed entitlement (LicensingOptions.LicenseToken / ~/.aidotnet/tensors-entitlement.json) " +
                "failed verification: " + (entitlement.Message ?? "(no detail)") +
                " Remove it to fall back to key/trial licensing, or obtain a valid entitlement from admin@aidotnet.dev.",
                trialDaysElapsed: null, operationsPerformed: null,
                keyStatus: LicenseKeyStatus.Invalid,
                requiredCapability: requiredCapability);
        }

        // Resolve key: AsyncLocal > env var > file. None present →
        // fall through to the trial path.
        var key = ResolveActiveKey();
        if (key is not null)
        {
            var validator = GetValidator(key);
            var result = validator.Validate();

            if (result.Status == LicenseKeyStatus.Active && result.HasCapability(requiredCapability))
            {
                // Active validation restores the pending allowance: a transient outage that recovers should
                // leave one allowance for the next outage.
                System.Threading.Interlocked.Exchange(ref _pendingAllowanceConsumed, 0);
                return;
            }
            if (result.Status == LicenseKeyStatus.Active && !result.HasCapability(requiredCapability))
                throw new LicenseRequiredException(
                    $"License is active but does not include the '{requiredCapability}' capability " +
                    $"required for tensor {operationLabel}. Tier: {result.Tier ?? "(unknown)"}.",
                    trialDaysElapsed: null,
                    operationsPerformed: null,
                    keyStatus: LicenseKeyStatus.CapabilityMissing,
                    requiredCapability: requiredCapability);

            if (result.Status == LicenseKeyStatus.ValidationPending)
            {
                // Deliberate offline mode never checked the key and never will: deny it before any allowance.
                if (LicenseValidator.IsDeliberatelyOffline(key))
                    throw new LicenseRequiredException(
                        "Licensing is offline (AIDOTNET_LICENSE_OFFLINE, or an empty ServerUrl) and the tensor layer " +
                        "cannot verify this key without its server. Turn offline mode off to validate it, or use an " +
                        "offline aidn2 entitlement.",
                        trialDaysElapsed: null,
                        operationsPerformed: null,
                        keyStatus: LicenseKeyStatus.ValidationPending,
                        requiredCapability: requiredCapability);

                // A genuine outage: the process's first pending result is allowed (bootstraps users on a flaky
                // network); later ones -- which the validator returns from its cached pending throughout the grace
                // window, for this key or any other -- are rejected, so persistent network failure cannot loop
                // through unlimited operations.
                if (System.Threading.Interlocked.CompareExchange(ref _pendingAllowanceConsumed, 1, 0) == 0)
                    return;

                throw new LicenseRequiredException(
                    "License server unreachable and the one-call validation-pending allowance " +
                    "has already been consumed in this process. Restore network connectivity to " +
                    "re-validate, or fall back to upstream AiDotNet for offline HMAC verification.",
                    trialDaysElapsed: null,
                    operationsPerformed: null,
                    keyStatus: LicenseKeyStatus.ValidationPending,
                    requiredCapability: requiredCapability);
            }

            // Anything else (Expired / Revoked / Invalid / SeatLimit) → throw.
            throw new LicenseRequiredException(
                $"License key validation failed (status={result.Status}): {result.Message ?? "(no message)"}.",
                trialDaysElapsed: null,
                operationsPerformed: null,
                keyStatus: result.Status,
                requiredCapability: requiredCapability);
        }

        // No key configured → consult the trial state. The
        // load → IsExpired → increment → save sequence runs under
        // _trialStateGate so concurrent EnforceCore calls can't race
        // and lose increments; see _trialStateGate's comment.
        string trialPath = _trialFilePathOverride.Value ?? TrialState.DefaultPath;
        lock (_trialStateGate)
        {
            var trial = TrialState.Load(trialPath);
            var now = DateTimeOffset.UtcNow;
            if (trial.IsExpired(now))
            {
                int daysElapsed = (int)(now - trial.StartedAt).TotalDays;
                throw new LicenseRequiredException(
                    $"Free trial for AiDotNet.Tensors has expired ({trial.OperationsConsumed} operations / {daysElapsed} days). " +
                    "Set LicensingOptions.LicenseKey or call PersistenceGuard.SetActiveLicenseKey to continue.",
                    trialDaysElapsed: daysElapsed,
                    operationsPerformed: trial.OperationsConsumed,
                    keyStatus: null,
                    requiredCapability: requiredCapability);
            }

            // Tick the counter and persist.
            trial.OperationsConsumed++;
            trial.Save(trialPath);
        }
#endif
    }

    private static AiDotNetTensorsLicenseKey? ResolveActiveKey()
    {
        if (_activeKey.Value is { } explicitKey) return explicitKey;
        if (_testConfiguredLicenseSourcesSuppressed.Value) return null;

        // LicensingOptions.LicenseKey, or while it is unset the deprecated AIDOTNET_LICENSE_KEY (the name upstream
        // uses, so setting the variable once still configures both packages).
        try
        {
            string? envKey = LicensingOptions.LicenseKey;
            if (!string.IsNullOrWhiteSpace(envKey))
                return new AiDotNetTensorsLicenseKey(envKey!);
        }
        catch { /* SecurityException etc. — fall through */ }

        // File: ~/.aidotnet/license.key (also matches upstream).
        try
        {
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string path = Path.Combine(home, ".aidotnet", "license.key");
            if (File.Exists(path))
            {
                string content = File.ReadAllText(path).Trim();
                if (!string.IsNullOrWhiteSpace(content))
                    return new AiDotNetTensorsLicenseKey(content);
            }
        }
        catch { /* IOException / SecurityException — fall through */ }

        return null;
    }

    /// <summary>
    /// Test hook — clears the validator cache and per-key
    /// pending-consumed markers so a test can configure a new key
    /// and have the next call hit the validator fresh rather than
    /// seeing the previous test's cached result or its consumed
    /// pending allowance.
    /// </summary>
    internal static void ClearValidatorCacheForTesting()
    {
        _validators.Clear();
        System.Threading.Interlocked.Exchange(ref _pendingAllowanceConsumed, 0);
        lock (_entitlementLock)
        {
            _entitlementResolved = false;
            _entitlement = null;
        }
        // The aidn2 path no longer caches (it re-verifies per enforcement), so there is nothing to reset
        // here for it — a fresh env/disk/active-key resolution happens on the next EnforceCore call.
    }
}
