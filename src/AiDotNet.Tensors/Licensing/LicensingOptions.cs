// Copyright (c) CrowdTrainer LLC. All rights reserved.
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Tensors.Licensing;

/// <summary>
/// Process-wide licensing configuration: the license key, a signed entitlement token and the expected scope.
/// </summary>
/// <remarks>
/// Each setting replaces an <c>AIDOTNET_LICENSE_*</c> environment variable, now deprecated: the variable is read only
/// while its setting has never been set, with a warning the first time that names the variable and never its value,
/// and a set value always wins over it. The settings are read every time a license is checked, so a value set at any
/// point applies to the next check. Their values are secrets: nothing in the library logs them.
/// </remarks>
public static class LicensingOptions
{
    internal static readonly LegacyEnvironmentOption<string?> LicenseKeyOption = LegacyEnvironmentParse.Path(
        "AIDOTNET_LICENSE_KEY", "LicensingOptions.LicenseKey", readEveryTime: true);

    /// <summary>
    /// The license key: an <c>aidn2.</c> token verified offline, or a server key (<c>AIDN-*</c> / <c>aidn.</c>) checked
    /// online. Default: none. Replaces <c>AIDOTNET_LICENSE_KEY</c>. A key passed to the persistence APIs directly
    /// still wins over this.
    /// </summary>
    public static string? LicenseKey { get => LicenseKeyOption.Value; set => LicenseKeyOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> LicenseTokenOption = LegacyEnvironmentParse.Path(
        "AIDOTNET_LICENSE_TOKEN", "LicensingOptions.LicenseToken", readEveryTime: true);

    /// <summary>
    /// A signed entitlement token: its JSON inline (text starting with <c>{</c>) or the path of a file holding it.
    /// Default: none. Replaces <c>AIDOTNET_LICENSE_TOKEN</c>.
    /// </summary>
    public static string? LicenseToken { get => LicenseTokenOption.Value; set => LicenseTokenOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> LicenseScopeOption = LegacyEnvironmentParse.Path(
        "AIDOTNET_LICENSE_SCOPE", "LicensingOptions.LicenseScope", readEveryTime: true);

    /// <summary>
    /// The scope this host expects: a token or entitlement that carries a <c>scope</c> claim is accepted only when the
    /// claim equals this value; one without the claim is accepted anywhere. Default: none (only unscoped tokens are
    /// accepted). Replaces <c>AIDOTNET_LICENSE_SCOPE</c>.
    /// </summary>
    public static string? LicenseScope { get => LicenseScopeOption.Value; set => LicenseScopeOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> OfflineOnlyOption = new(
        LicensingOfflineMode.EnvVarName, "LicensingOptions.OfflineOnly", defaultValue: false,
        parse: LicensingOfflineMode.IsEnabledValue, readEveryTime: true);

    /// <summary>
    /// Keeps every licensing and telemetry call on this machine: no license server, revocation download, token issue,
    /// seat lease, telemetry or GPU-tuning exchange. A signed <c>aidn2.</c> token is still verified locally; a key that
    /// can only be checked online is never reported valid (fails closed). Default: false. Replaces
    /// <c>AIDOTNET_LICENSE_OFFLINE</c>, which the upstream AiDotNet SDK also reads; any value of it other than empty,
    /// <c>0</c>, <c>false</c>, <c>no</c> or <c>off</c> turns this on.
    /// </summary>
    public static bool OfflineOnly { get => OfflineOnlyOption.Value; set => OfflineOnlyOption.Set(value); }
}
