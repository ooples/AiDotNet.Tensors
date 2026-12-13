using System;
using System.IO;

namespace AiDotNet.Tensors.Licensing;

/// <summary>How long the license server should hold this machine's seat after its last validation.</summary>
internal enum LicenseSeatMode
{
    /// <summary>A workstation or server: the key's full activation lease (7 days).</summary>
    Persistent,

    /// <summary>A CI job or throwaway container: a short lease that frees itself soon after the process exits.</summary>
    Ephemeral
}

/// <summary>
/// Detects the seat mode sent to the license server as <c>seat_mode</c>, mirroring the AiDotNet SDK
/// (ooples/AiDotNet#2856) so one key behaves the same in both packages.
/// </summary>
/// <remarks>
/// <para><b>Why:</b> the server counts one seat per <c>machine_id_hash</c>. A container has no <c>/etc/machine-id</c>,
/// so its fingerprint falls back to its random hostname, and every CI container became a new machine holding a seat
/// for the full 7-day lease. CI systems and containers without a persistent machine id now ask for an ephemeral
/// lease instead.</para>
/// <para>The mode is detected only: there is no override variable, and the seat identity is still the machine
/// fingerprint (<see cref="TensorsMachineFingerprint"/>).</para>
/// </remarks>
internal static class LicenseSeatIdentity
{
    private const string LinuxMachineIdPath = "/etc/machine-id";
    private static readonly string[] ContainerMarkerPaths = { "/.dockerenv", "/run/.containerenv" };

    // Variables a CI system sets to a truthy value.
    private static readonly string[] CiFlagVariables = { "CI", "GITHUB_ACTIONS", "TF_BUILD", "GITLAB_CI", "BUILDKITE" };

    // Variables whose mere presence identifies a CI system.
    private static readonly string[] CiPresenceVariables = { "JENKINS_URL", "TEAMCITY_VERSION" };

    /// <summary>The seat mode of the current process.</summary>
    internal static LicenseSeatMode GetSeatMode() =>
        GetSeatMode(Environment.GetEnvironmentVariable, SafeFileExists, SafeReadMachineId);

    /// <summary>The seat mode for the given environment, file probe and Linux machine id reader (for tests).</summary>
    internal static LicenseSeatMode GetSeatMode(
        Func<string, string?> readEnv,
        Func<string, bool> fileExists,
        Func<string?> readLinuxMachineId)
    {
        if (readEnv is null) throw new ArgumentNullException(nameof(readEnv));
        if (fileExists is null) throw new ArgumentNullException(nameof(fileExists));
        if (readLinuxMachineId is null) throw new ArgumentNullException(nameof(readLinuxMachineId));

        if (IsCi(readEnv)) return LicenseSeatMode.Ephemeral;
        if (IsContainerWithoutMachineId(fileExists, readLinuxMachineId)) return LicenseSeatMode.Ephemeral;
        return LicenseSeatMode.Persistent;
    }

    /// <summary>The value sent as <c>seat_mode</c>.</summary>
    internal static string ToWireValue(LicenseSeatMode mode) => mode switch
    {
        LicenseSeatMode.Ephemeral => "ephemeral",
        _ => "persistent"
    };

    private static bool IsCi(Func<string, string?> readEnv)
    {
        foreach (string name in CiFlagVariables)
        {
            string? value = readEnv(name);
            if (value is null) continue;
            string v = value.Trim();
            if (v == "1" || string.Equals(v, "true", StringComparison.OrdinalIgnoreCase)) return true;
        }

        foreach (string name in CiPresenceVariables)
        {
            string? value = readEnv(name);
            if (value is not null && value.Trim().Length > 0) return true;
        }

        return false;
    }

    private static bool IsContainerWithoutMachineId(Func<string, bool> fileExists, Func<string?> readLinuxMachineId)
    {
        bool inContainer = false;
        foreach (string marker in ContainerMarkerPaths)
        {
            if (fileExists(marker))
            {
                inContainer = true;
                break;
            }
        }

        if (!inContainer) return false;
        string? machineId = readLinuxMachineId();
        return machineId is null || machineId.Trim().Length == 0;
    }

    private static bool SafeFileExists(string path)
    {
        try
        {
            return File.Exists(path);
        }
        catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is System.Security.SecurityException)
        {
            System.Diagnostics.Trace.TraceWarning("LicenseSeatIdentity: cannot probe " + path + ": " + ex.GetType().Name);
            return false;
        }
    }

    private static string? SafeReadMachineId()
    {
        try
        {
            return File.Exists(LinuxMachineIdPath) ? File.ReadAllText(LinuxMachineIdPath) : null;
        }
        catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is System.Security.SecurityException)
        {
            System.Diagnostics.Trace.TraceWarning("LicenseSeatIdentity: cannot read " + LinuxMachineIdPath + ": " + ex.GetType().Name);
            return null;
        }
    }
}
