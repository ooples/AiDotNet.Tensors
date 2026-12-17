// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;

namespace AiDotNet.Tensors.Licensing;

/// <summary>
/// Process-wide switch that keeps every licensing and telemetry call on this machine: no license server, no
/// revocation-list download, no offline-token issue, no seat lease, no telemetry and no GPU-tuning exchange.
/// </summary>
/// <remarks>
/// <para>Set <see cref="LicensingOptions.OfflineOnly"/> (or <c>AIDOTNET_LICENSE_OFFLINE=1</c>) on a machine that must never contact the AiDotNet license service (the
/// upstream AiDotNet SDK reads the same variable). It behaves like <see cref="AiDotNetTensorsLicenseKey.ServerUrl"/>
/// set to an empty string, for every key. It fails closed: the tensor layer has no build key, so a server-validated
/// or legacy <c>aidn.</c> key is never reported as valid. A machine-bound signed <c>aidn2.</c> token is still
/// granted locally by <see cref="AsymmetricEntitlementVerifier"/>. A licensing request that is still attempted
/// throws <see cref="InvalidOperationException"/> before a connection is opened.</para>
/// <para>Any value other than empty, <c>0</c>, <c>false</c>, <c>no</c> or <c>off</c> turns the switch on, so a
/// mistyped value keeps the machine offline. The variable is read on every check until the option is set.</para>
/// </remarks>
internal static class LicensingOfflineMode
{
    /// <summary>The environment variable that turns offline-only licensing on.</summary>
    internal const string EnvVarName = "AIDOTNET_LICENSE_OFFLINE";

    /// <summary>True when <see cref="LicensingOptions.OfflineOnly"/> (or <c>AIDOTNET_LICENSE_OFFLINE</c>) asks for offline-only licensing.</summary>
    internal static bool IsEnabled => LicensingOptions.OfflineOnly;

    /// <summary>Interprets a value of <c>AIDOTNET_LICENSE_OFFLINE</c>; unknown values count as on (fail closed).</summary>
    internal static bool IsEnabledValue(string? value)
    {
        if (value is null) return false;
        string trimmed = value.Trim();
        if (trimmed.Length == 0) return false;
        return !(trimmed == "0"
            || string.Equals(trimmed, "false", StringComparison.OrdinalIgnoreCase)
            || string.Equals(trimmed, "no", StringComparison.OrdinalIgnoreCase)
            || string.Equals(trimmed, "off", StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>Throws before a licensing request to <paramref name="url"/> when offline mode is on.</summary>
    internal static void ThrowIfEnabled(string url)
    {
        if (!IsEnabled) return;
        // Only the host is named: a URL can carry query parameters that do not belong in a log.
        string host = Uri.TryCreate(url, UriKind.Absolute, out var uri) ? uri.Host : "an invalid URL";
        throw new InvalidOperationException(
            "Licensing network access is disabled (" + EnvVarName + "); refused request to " + host + ".");
    }
}
