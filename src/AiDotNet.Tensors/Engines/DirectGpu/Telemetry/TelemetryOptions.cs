// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.Telemetry;

/// <summary>
/// Process-wide settings of the optional, anonymous hardware-tuning telemetry. It is off unless <see cref="Enabled"/>
/// is set: no caller can turn it on any other way.
/// </summary>
/// <remarks>
/// Each setting replaces an <c>AIDOTNET_TELEMETRY*</c> environment variable, now deprecated: the variable is read only
/// while its setting has never been set, with a warning that names the variable and never its value (the key is a
/// credential), and a set value always wins over it. Telemetry clients read them when they are created.
/// </remarks>
public static class TelemetryOptions
{
    internal static readonly LegacyEnvironmentOption<bool> EnabledOption = new(
        "AIDOTNET_TELEMETRY", "TelemetryOptions.Enabled", false,
        static v => string.Equals(v, "true", StringComparison.OrdinalIgnoreCase), readEveryTime: true);

    /// <summary>The opt-in: telemetry runs only when this is true (and an endpoint and key are configured). Default:
    /// off. Replaces <c>AIDOTNET_TELEMETRY=true</c>. Always reads false while <c>AIDOTNET_LICENSE_OFFLINE</c> is on.</summary>
    public static bool Enabled
    {
        // AIDOTNET_LICENSE_OFFLINE keeps the machine off the network, so it overrides the opt-in.
        get => EnabledOption.Value && !Licensing.LicensingOfflineMode.IsEnabled;
        set => EnabledOption.Set(value);
    }

    internal static readonly LegacyEnvironmentOption<string?> EndpointOption = LegacyEnvironmentParse.Path(
        "AIDOTNET_TELEMETRY_URL", "TelemetryOptions.Endpoint", readEveryTime: true);

    /// <summary>The HTTPS endpoint telemetry posts to, or null for the one built into the package. Replaces
    /// <c>AIDOTNET_TELEMETRY_URL</c>.</summary>
    public static string? Endpoint { get => EndpointOption.Value; set => EndpointOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> KeyOption = LegacyEnvironmentParse.Path(
        "AIDOTNET_TELEMETRY_KEY", "TelemetryOptions.Key", readEveryTime: true);

    /// <summary>The endpoint's API key, or null for the one built into the package. A credential: never logged.
    /// Replaces <c>AIDOTNET_TELEMETRY_KEY</c>.</summary>
    public static string? Key { get => KeyOption.Value; set => KeyOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> SuppressNoticeOption = new(
        "AIDOTNET_TELEMETRY_NOTICE_SUPPRESS", "TelemetryOptions.SuppressNotice", false,
        static v => string.Equals(v, "true", StringComparison.OrdinalIgnoreCase) || v == "1", readEveryTime: true);

    /// <summary>Suppresses the one-line notice that telemetry is available and off. Default: off. Replaces
    /// <c>AIDOTNET_TELEMETRY_NOTICE_SUPPRESS</c>.</summary>
    public static bool SuppressNotice { get => SuppressNoticeOption.Value; set => SuppressNoticeOption.Set(value); }
}
