// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Text;
using System.Text.Json;
#if NETCOREAPP
using System.Net.Http;
#endif

namespace AiDotNet.Tensors.Licensing;

/// <summary>
/// Tensor-layer license validator. Hits the same Supabase Edge Function
/// the upstream <c>AiDotNet</c> validator uses, sends a
/// <c>package=AiDotNet.Tensors</c> hint so the server attaches the
/// right per-tier capability set, and caches the result with an
/// offline grace window.
/// </summary>
/// <remarks>
/// <para><b>Why a validator in the tensor layer:</b></para>
/// <para>
/// The user explicitly asked for the tensor layer to participate in
/// license enforcement so reading a <c>.gguf</c> / <c>.safetensors</c>
/// file via the public API requires a valid license. The same key
/// works in upstream <c>AiDotNet</c> — both layers hit the same server
/// — but the tensor layer can also stand alone for users who only
/// pull the <c>AiDotNet.Tensors</c> NuGet.
/// </para>
/// <para><b>What this validator does NOT do (delegated to upstream):</b></para>
/// <list type="bullet">
///   <item><description>Offline HMAC verification against an embedded
///   build key. The tensor layer doesn't ship a build secret —
///   offline-only validation always returns
///   <see cref="LicenseKeyStatus.ValidationPending"/> until the server
///   is reachable, then caches per <c>OfflineGracePeriod</c>.</description></item>
///   <item><description>Trial-counter management. That lives in
///   <see cref="TrialState"/> and is consulted by
///   <see cref="PersistenceGuard"/> when no key is configured.</description></item>
/// </list>
/// </remarks>
public sealed class LicenseValidator
{
    /// <summary>
    /// Default endpoint — same Supabase Edge Function the upstream
    /// validator uses so a single key works in both packages.
    /// </summary>
    public const string DefaultServerUrl =
        "https://yfkqwpgjahoamlgckjib.supabase.co/functions/v1/validate-license";

    private readonly AiDotNetTensorsLicenseKey _licenseKey;
    private LicenseValidationResult? _cached;
    private readonly object _cacheLock = new();

#if NETCOREAPP
    private static readonly HttpClient SharedHttpClient = new()
    {
        Timeout = TimeSpan.FromSeconds(15)
    };
#endif

    /// <summary>The most recent cached validation result, or null.</summary>
    public LicenseValidationResult? CachedResult
    {
        get { lock (_cacheLock) return _cached; }
    }

    /// <summary>Creates a validator for the given key.</summary>
    public LicenseValidator(AiDotNetTensorsLicenseKey licenseKey)
    {
        _licenseKey = licenseKey ?? throw new ArgumentNullException(nameof(licenseKey));
    }

    /// <summary>
    /// Whether validation is deliberately kept off the network for this key: explicit offline-only mode
    /// (<c>ServerUrl == ""</c>) or the process-wide <c>AIDOTNET_LICENSE_OFFLINE</c> switch. The key is then never
    /// checked, so its ValidationPending result is a refusal, not an outage.
    /// </summary>
    internal static bool IsDeliberatelyOffline(AiDotNetTensorsLicenseKey key)
        => (key.ServerUrl is not null && key.ServerUrl.Trim().Length == 0) || LicensingOfflineMode.IsEnabled;

    /// <summary>
    /// Validates the configured license key. Uses the shared default
    /// server unless <see cref="AiDotNetTensorsLicenseKey.ServerUrl"/>
    /// is set. Caches the result for the configured offline grace
    /// window so subsequent calls don't re-hit the network.
    /// </summary>
    public LicenseValidationResult Validate()
    {
        if (string.IsNullOrWhiteSpace(_licenseKey.Key))
        {
            return Cache(new LicenseValidationResult(
                LicenseKeyStatus.Invalid,
                tier: null, expiresAt: null, validatedAt: DateTimeOffset.UtcNow,
                message: "License key is empty.",
                capabilities: null));
        }

        if (!ValidateKeyFormat(_licenseKey.Key))
        {
            return Cache(new LicenseValidationResult(
                LicenseKeyStatus.Invalid,
                tier: null, expiresAt: null, validatedAt: DateTimeOffset.UtcNow,
                message: "License key format is invalid. Expected aidn.{id}.{signature} or AIDN-*-{hex}.",
                capabilities: null));
        }

        if (IsDeliberatelyOffline(_licenseKey))
        {
            // No build key in the tensor layer → can't HMAC-verify
            // signed keys offline. Surface as ValidationPending; PersistenceGuard denies it outright (no pending
            // allowance), because the key was never checked and offline mode will not check it later.
            return Cache(new LicenseValidationResult(
                LicenseKeyStatus.ValidationPending,
                tier: null, expiresAt: null, validatedAt: DateTimeOffset.UtcNow,
                message: "Tensor-layer offline-only mode is not supported (no embedded build key). " +
                         "Allow online validation or use upstream AiDotNet for offline verification.",
                capabilities: null));
        }

        // Cache hit within grace window — return without hitting the network.
        lock (_cacheLock)
        {
            if (_cached is not null
                && _cached.Status == LicenseKeyStatus.Active
                && _cached.ValidatedAt + _licenseKey.OfflineGracePeriod > DateTimeOffset.UtcNow
                // A background seat renewal was denied: the cached Active is stale, ask the server again.
                && !EphemeralSeatRenewal.TryGetDenial(_licenseKey, out _))
            {
                return _cached;
            }
        }

        LicenseValidationResult result;
        try
        {
            result = ValidateOnline();
        }
        // Any non-fatal failure (network, TLS, a malformed reply, ...) is an outage; a fatal runtime error propagates
        // instead of being served as a cached grace result.
        catch (Exception ex) when (!EphemeralSeatRenewal.IsFatal(ex))
        {
            Trace.TraceWarning(
                "AiDotNet.Tensors LicenseValidator: online validation failed: "
                + ex.GetType().Name + ": " + ex.Message);
            return AfterOutage();
        }

        // A server-side failure (5xx, "server_error") says nothing about the key: treat it like an unreachable server,
        // so a valid cached result keeps working through its grace window instead of being replaced by a denial.
        if (result.Status == LicenseKeyStatus.ValidationPending) return AfterOutage();

        if (result.Status == LicenseKeyStatus.Active)
        {
            // v2 hybrid: off the hot path (background, throttled), refresh the signed CRL and — for a server
            // AIDN-* key — mint + cache a fresh machine-bound offline aidn2 token, so this key keeps working
            // (with correct caps, still revocable) the next time the server is unreachable. Best-effort:
            // never blocks or throws into this result.
            // The server accepts the key again: a denial an earlier background renewal recorded no longer applies.
            EphemeralSeatRenewal.ClearDenial(_licenseKey);
            TensorsOnlineLicenseServices.RefreshInBackground(
                _licenseKey.ServerUrl ?? DefaultServerUrl,
                _licenseKey.Key,
                TensorsMachineFingerprint.GetMachineIdHash());
            // A short ephemeral seat lease must be renewed while the process works, not only when it next
            // validates (ooples/AiDotNet#2856).
            EphemeralSeatRenewal.TrackIfEphemeral(_licenseKey);
        }

        return Cache(result);
    }

    // The server was unreachable or failed: the cached result while it is inside its grace window, else Expired
    // (a stale cache) or ValidationPending (no cache).
    private LicenseValidationResult AfterOutage()
    {
        // The server denied this key's seat renewal and cannot be reached to say otherwise: that denial is the
        // latest verdict, so neither the cached Active nor its grace window may outlive it.
        if (EphemeralSeatRenewal.TryGetDenial(_licenseKey, out var renewalDenial))
        {
            return Cache(new LicenseValidationResult(
                renewalDenial,
                tier: null, expiresAt: null, validatedAt: DateTimeOffset.UtcNow,
                message: "The license server denied this machine's seat renewal (" + renewalDenial + ").",
                capabilities: null));
        }

        lock (_cacheLock)
        {
            if (_cached is not null
                && _cached.ValidatedAt + _licenseKey.OfflineGracePeriod > DateTimeOffset.UtcNow)
            {
                return _cached;
            }

            if (_cached is not null)
            {
                var expired = new LicenseValidationResult(
                    LicenseKeyStatus.Expired,
                    tier: _cached.Tier,
                    expiresAt: _cached.ExpiresAt,
                    validatedAt: DateTimeOffset.UtcNow,
                    message: "License server unreachable and grace period exceeded.",
                    capabilities: null);
                _cached = expired;
                return expired;
            }
        }

        return Cache(new LicenseValidationResult(
            LicenseKeyStatus.ValidationPending,
            tier: null, expiresAt: null, validatedAt: DateTimeOffset.UtcNow,
            message: "License server unreachable. Initial validation pending.",
            capabilities: null));
    }

    private LicenseValidationResult Cache(LicenseValidationResult r)
    {
        lock (_cacheLock) _cached = r;
        return r;
    }

    /// <summary>
    /// True iff <paramref name="key"/> is in <c>aidn.{id}.{sig}</c>
    /// format (signed offline-eligible) or <c>AIDN-*-{hex}</c> format
    /// (server-validated). Mirrors the upstream check so the same key
    /// strings work in both packages.
    /// </summary>
    public static bool ValidateKeyFormat(string key)
        => IsSignedKeyFormat(key) || IsServerValidatedKeyFormat(key);

    internal static bool IsSignedKeyFormat(string key)
    {
        var parts = key.Split('.');
        if (parts.Length != 3 || parts[0] != "aidn"
            || parts[1].Length == 0 || parts[2].Length == 0)
            return false;
        for (int i = 0; i < parts[1].Length; i++)
            if (!char.IsLetterOrDigit(parts[1][i])) return false;
        // Signature is base64url — letters, digits, plus the URL-safe
        // sigil set ('-', '_') and the legacy non-URL-safe ('+', '/')
        // pair, plus any '=' padding chars at the end. Reject anything
        // outside that set so a malformed key fails offline rather than
        // round-tripping to the server.
        for (int i = 0; i < parts[2].Length; i++)
        {
            char c = parts[2][i];
            bool ok = char.IsLetterOrDigit(c)
                   || c == '-' || c == '_'
                   || c == '+' || c == '/'
                   || c == '=';
            if (!ok) return false;
        }
        return true;
    }

    internal static bool IsServerValidatedKeyFormat(string key)
    {
        var parts = key.Split('-');
        if (parts.Length < 4
            || !parts[0].Equals("AIDN", StringComparison.OrdinalIgnoreCase))
            return false;
        string last = parts[parts.Length - 1];
        if (last.Length < 8) return false;
        for (int i = 0; i < last.Length; i++)
        {
            char c = last[i];
            bool isHex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
            if (!isHex) return false;
        }
        return true;
    }

    /// <summary>
    /// The validate-license request body: the main SDK's fields (<c>license_key</c>, <c>machine_id_hash</c>,
    /// <c>package</c>, <c>seat_mode</c>, and <c>hostname</c>/<c>os_description</c> with telemetry on), plus this
    /// layer's <c>nonce</c> and optional <c>environment</c>. The server rejects a request without
    /// <c>machine_id_hash</c> (400 <c>missing_fields</c>). Visible to tests.
    /// </summary>
    internal Dictionary<string, string?> BuildRequestBody(string nonce)
    {
        var body = new Dictionary<string, string?>
        {
            ["license_key"] = _licenseKey.Key,
            // Same hash as the main SDK's LicenseValidator.GetMachineIdHash(), so one machine holds one seat
            // whichever package validates.
            ["machine_id_hash"] = TensorsMachineFingerprint.GetMachineIdHash(),
            // Analytics hint only: the server returns the full capability set the tier authorises either way.
            ["package"] = "AiDotNet.Tensors",
            // A CI job or throwaway container asks for a short seat lease (LicenseSeatIdentity, ooples/AiDotNet#2856).
            ["seat_mode"] = LicenseSeatIdentity.ToWireValue(LicenseSeatIdentity.GetSeatMode()),
            ["nonce"] = nonce,
        };
        if (_licenseKey.Environment is not null)
            body["environment"] = _licenseKey.Environment;
        if (_licenseKey.EnableTelemetry)
        {
            try { body["hostname"] = Environment.MachineName; }
            catch (Exception ex) when (ex is InvalidOperationException || ex is System.Security.SecurityException)
            {
                Trace.TraceWarning("AiDotNet.Tensors LicenseValidator: unable to read MachineName: " + ex.GetType().Name);
            }

            try { body["os_description"] = System.Runtime.InteropServices.RuntimeInformation.OSDescription; }
            catch (Exception ex) when (ex is InvalidOperationException || ex is System.Security.SecurityException || ex is PlatformNotSupportedException)
            {
                Trace.TraceWarning("AiDotNet.Tensors LicenseValidator: unable to read OSDescription: " + ex.GetType().Name);
            }
        }

        return body;
    }

    private LicenseValidationResult ValidateOnline()
    {
        string url = _licenseKey.ServerUrl ?? DefaultServerUrl;
        LicensingOfflineMode.ThrowIfEnabled(url);

        // Per-request nonce: the server binds it into its signed response so a
        // captured/spoofed response can't be replayed (the nonce won't match the
        // next request). Always sent; only ENFORCED when RequireSignedResponse.
        string nonce = LicenseResponseVerifier.NewNonce();
        var body = BuildRequestBody(nonce);
        string json = JsonSerializer.Serialize(body);

#if !NETCOREAPP
        return PostNet471(url, json, nonce, _licenseKey.RequireSignedResponse);
#else
        return PostModern(url, json, nonce, _licenseKey.RequireSignedResponse);
#endif
    }

#if !NETCOREAPP
    private LicenseValidationResult PostNet471(string url, string json, string nonce, bool requireSigned)
    {
        var req = (HttpWebRequest)WebRequest.Create(url);
        req.Method = "POST";
        req.ContentType = "application/json";
        req.Timeout = 15_000;
        var bodyBytes = Encoding.UTF8.GetBytes(json);
        req.ContentLength = bodyBytes.Length;
        using (var rs = req.GetRequestStream()) rs.Write(bodyBytes, 0, bodyBytes.Length);

        HttpWebResponse response;
        try
        {
            response = (HttpWebResponse)req.GetResponse();
        }
        catch (WebException ex) when (ex.Response is HttpWebResponse errorResponse)
        {
            // The server answers a denial with 403 (and a malformed request with 400) and a JSON body that says why.
            response = errorResponse;
        }

        using var resp = response;
        using var stream = resp.GetResponseStream() ?? Stream.Null;
        using var reader = new StreamReader(stream, Encoding.UTF8);
        string responseJson = reader.ReadToEnd();
        return ParseResponse(responseJson, (int)resp.StatusCode, nonce, requireSigned);
    }
#else
    private LicenseValidationResult PostModern(string url, string json, string nonce, bool requireSigned)
    {
        var content = new StringContent(json, Encoding.UTF8, "application/json");
        var response = SharedHttpClient.PostAsync(url, content).GetAwaiter().GetResult();
        string responseJson = response.Content.ReadAsStringAsync().GetAwaiter().GetResult();
        return ParseResponse(responseJson, (int)response.StatusCode, nonce, requireSigned);
    }
#endif

    /// <summary>
    /// Parses the server response into a <see cref="LicenseValidationResult"/>.
    /// Visible to tests so the parser can be exercised without a live
    /// server.
    /// </summary>
    internal static LicenseValidationResult ParseResponse(
        string responseJson, int statusCode, string? nonce = null, bool requireSigned = false)
    {
        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(responseJson);
        }
        catch (JsonException ex)
        {
            bool ok2xx = statusCode >= 200 && statusCode < 300;
            return new LicenseValidationResult(
                statusCode >= 500 ? LicenseKeyStatus.ValidationPending : LicenseKeyStatus.Invalid,
                tier: null, expiresAt: null, validatedAt: DateTimeOffset.UtcNow,
                message: ok2xx
                    ? "Failed to parse license server response: " + ex.Message
                    : $"License server returned HTTP {statusCode}.",
                capabilities: null);
        }

        using var response = doc;
        try
        {
            var root = response.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                return new LicenseValidationResult(
                    statusCode >= 500 ? LicenseKeyStatus.ValidationPending : LicenseKeyStatus.Invalid,
                    tier: null, expiresAt: null, validatedAt: DateTimeOffset.UtcNow,
                    message: "Invalid server response.", capabilities: null);
            }

            // The deployed validate-license function answers { valid, tier?, error?, message?, capabilities?, ... }
            // with 200 when valid, 403 when denied, 400 for a malformed request and 500 for a server failure; the
            // mapping is the main SDK's (AiDotNet LicenseValidator.ParseResponse). The { status, ... } shape of the
            // signed-response draft (build/license-server) is still read when "valid" is absent.
            string? statusStr = root.TryGetProperty("status", out var s) && s.ValueKind == JsonValueKind.String
                ? s.GetString() : null;
            string? error = root.TryGetProperty("error", out var e) && e.ValueKind == JsonValueKind.String
                ? e.GetString() : null;
            LicenseKeyStatus status;
            if (root.TryGetProperty("valid", out var validEl)
                && (validEl.ValueKind == JsonValueKind.True || validEl.ValueKind == JsonValueKind.False))
            {
                status = validEl.ValueKind == JsonValueKind.True ? LicenseKeyStatus.Active : FromServerError(error, statusCode);
            }
            else if (statusStr is not null)
            {
                status = statusStr switch
                {
                    "active" => LicenseKeyStatus.Active,
                    "expired" => LicenseKeyStatus.Expired,
                    "revoked" => LicenseKeyStatus.Revoked,
                    "seat_limit_reached" => LicenseKeyStatus.SeatLimitReached,
                    _ => LicenseKeyStatus.Invalid,
                };
            }
            else
            {
                status = FromServerError(error, statusCode);
            }

            string? tier = root.TryGetProperty("tier", out var t) ? t.GetString() : null;
            DateTimeOffset? expiresAt = null;
            if (root.TryGetProperty("expires_at", out var exp) && exp.ValueKind == JsonValueKind.String)
            {
                if (DateTimeOffset.TryParse(exp.GetString(), out var parsed)) expiresAt = parsed;
            }
            string? message = root.TryGetProperty("message", out var m) && m.ValueKind == JsonValueKind.String
                ? m.GetString() : null;
            if (message is null && (statusCode < 200 || statusCode >= 300))
                message = $"License server returned HTTP {statusCode}.";

            var caps = new List<string>();
            if (root.TryGetProperty("capabilities", out var capsEl)
                && capsEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var cap in capsEl.EnumerateArray())
                {
                    if (cap.ValueKind == JsonValueKind.String)
                    {
                        var v = cap.GetString();
                        if (!string.IsNullOrEmpty(v)) caps.Add(v!);
                    }
                }
            }

            // Anti-spoof: when the caller requires it, the response MUST carry a
            // valid RSA signature over the canonical (nonce|status|tier|expires|
            // caps) form, verified against the embedded server key. The nonce
            // binding defeats replay of any captured response. A missing/invalid
            // signature degrades the result to Invalid — a spoofed server can't
            // forge "active". (Inert until RequireSignedResponse is enabled AND
            // the embedded response-signing key is real; see the server spec.)
            if (requireSigned)
            {
                string? signature = root.TryGetProperty("signature", out var sigEl) ? sigEl.GetString() : null;
                string? expiresRaw = root.TryGetProperty("expires_at", out var expRaw) ? expRaw.GetString() : null;
                bool ok = LicenseResponseVerifier.Verify(
                    // The status the result will carry, whichever field it came from: an unsigned "valid" added to a
                    // response signed with another status cannot change what is returned.
                    nonce ?? string.Empty, ToWireStatus(status), tier, expiresRaw, caps, signature);
                if (!ok)
                {
                    return new LicenseValidationResult(
                        LicenseKeyStatus.Invalid,
                        tier: null, expiresAt: null, validatedAt: DateTimeOffset.UtcNow,
                        message: "License server response failed signature verification " +
                                 "(RequireSignedResponse is enabled). Possible spoofed/MITM'd server.",
                        capabilities: null);
                }
            }

            return new LicenseValidationResult(
                status, tier, expiresAt,
                validatedAt: DateTimeOffset.UtcNow,
                message: message,
                capabilities: caps);
        }
        catch (InvalidOperationException ex)
        {
            // A field of an unexpected JSON kind (GetString on a number, say).
            Trace.TraceWarning("AiDotNet.Tensors LicenseValidator: malformed license server response: " + ex.GetType().Name);
            return new LicenseValidationResult(
                LicenseKeyStatus.Invalid,
                tier: null, expiresAt: null, validatedAt: DateTimeOffset.UtcNow,
                message: "Failed to parse license server response.",
                capabilities: null);
        }
    }

    // The error codes of the validate-license function and validate_license_key, mapped as the main SDK maps them.
    private static LicenseKeyStatus FromServerError(string? error, int statusCode) => error switch
    {
        "invalid_key" => LicenseKeyStatus.Invalid,
        "license_expired" => LicenseKeyStatus.Expired,
        "license_revoked" => LicenseKeyStatus.Revoked,
        "license_suspended" => LicenseKeyStatus.Revoked,
        "activation_limit" => LicenseKeyStatus.SeatLimitReached,
        "server_error" => LicenseKeyStatus.ValidationPending,
        "server_configuration_error" => LicenseKeyStatus.ValidationPending,
        "missing_fields" => LicenseKeyStatus.Invalid,
        "method_not_allowed" => LicenseKeyStatus.Invalid,
        _ => statusCode >= 500 ? LicenseKeyStatus.ValidationPending : LicenseKeyStatus.Invalid
    };

    // The status token of the signed-response canonical form, for a response that carries "valid" instead.
    private static string ToWireStatus(LicenseKeyStatus status) => status switch
    {
        LicenseKeyStatus.Active => "active",
        LicenseKeyStatus.Expired => "expired",
        LicenseKeyStatus.Revoked => "revoked",
        LicenseKeyStatus.SeatLimitReached => "seat_limit_reached",
        _ => "invalid"
    };
}
