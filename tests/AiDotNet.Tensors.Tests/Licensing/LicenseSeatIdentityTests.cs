using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Licensing;
using Xunit;

namespace AiDotNet.Tensors.Tests.Licensing;

/// <summary>
/// Seat mode detection sent as <c>seat_mode</c> (mirrors ooples/AiDotNet#2856): CI systems and containers without a
/// persistent machine id ask for an ephemeral seat lease; everything else keeps the persistent one.
/// </summary>
public class LicenseSeatIdentityTests
{
    private static LicenseSeatMode Mode(
        IDictionary<string, string>? env = null,
        ICollection<string>? files = null,
        string? machineId = "0123456789abcdef0123456789abcdef")
    {
        var variables = env ?? new Dictionary<string, string>();
        var existing = files ?? new List<string>();
        return LicenseSeatIdentity.GetSeatMode(
            name => variables.TryGetValue(name, out var value) ? value : null,
            path => existing.Contains(path),
            () => machineId);
    }

    [Fact]
    public void Mode_Workstation_IsPersistent()
    {
        Assert.Equal(LicenseSeatMode.Persistent, Mode());
    }

    [Theory]
    [InlineData("CI", "true")]
    [InlineData("CI", "1")]
    [InlineData("GITHUB_ACTIONS", "true")]
    [InlineData("TF_BUILD", "True")]
    [InlineData("GITLAB_CI", "true")]
    [InlineData("BUILDKITE", "true")]
    [InlineData("JENKINS_URL", "https://jenkins.example/")]
    [InlineData("TEAMCITY_VERSION", "2024.1")]
    public void Mode_CiSystem_IsEphemeral(string name, string value)
    {
        Assert.Equal(LicenseSeatMode.Ephemeral, Mode(new Dictionary<string, string> { [name] = value }));
    }

    [Theory]
    [InlineData("false")]
    [InlineData("0")]
    [InlineData("")]
    public void Mode_CiFlagNotTruthy_IsPersistent(string value)
    {
        Assert.Equal(LicenseSeatMode.Persistent, Mode(new Dictionary<string, string> { ["CI"] = value }));
    }

    [Theory]
    [InlineData("/.dockerenv")]
    [InlineData("/run/.containerenv")]
    public void Mode_ContainerWithoutMachineId_IsEphemeral(string marker)
    {
        Assert.Equal(LicenseSeatMode.Ephemeral, Mode(files: new List<string> { marker }, machineId: null));
        Assert.Equal(LicenseSeatMode.Ephemeral, Mode(files: new List<string> { marker }, machineId: "  \n"));
    }

    [Fact]
    public void Mode_ContainerWithPersistentMachineId_IsPersistent()
    {
        Assert.Equal(LicenseSeatMode.Persistent, Mode(files: new List<string> { "/.dockerenv" }));
    }

    [Fact]
    public void Mode_CiAndContainer_IsEphemeral()
    {
        Assert.Equal(LicenseSeatMode.Ephemeral,
            Mode(new Dictionary<string, string> { ["CI"] = "true" }, new List<string> { "/.dockerenv" }, null));
    }

    [Fact]
    public void WireValue_MatchesTheServerContract()
    {
        Assert.Equal("ephemeral", LicenseSeatIdentity.ToWireValue(LicenseSeatMode.Ephemeral));
        Assert.Equal("persistent", LicenseSeatIdentity.ToWireValue(LicenseSeatMode.Persistent));
    }

    [Fact]
    public void IssueRequest_CarriesThisProcessSeatMode()
    {
        var body = TensorsOnlineLicenseServices.BuildIssueRequestBody("AIDN-TEST-00", "hash");
        Assert.True(body.TryGetValue("seat_mode", out var mode));
        Assert.Equal(LicenseSeatIdentity.ToWireValue(LicenseSeatIdentity.GetSeatMode()), mode);
        Assert.Equal("hash", body["machine_id_hash"]);
        Assert.Equal("AiDotNet.Tensors", body["package"]);
    }

    private static string RenewalId() => "test-" + System.Guid.NewGuid().ToString("N");

    [Theory]
    [InlineData(LicenseKeyStatus.Revoked)]
    [InlineData(LicenseKeyStatus.Expired)]
    [InlineData(LicenseKeyStatus.Invalid)]
    [InlineData(LicenseKeyStatus.SeatLimitReached)]
    public void Renewal_StopsOnEveryDefinitiveDenial(LicenseKeyStatus denial)
    {
        string id = RenewalId();
        try
        {
            EphemeralSeatRenewal.Track(id, () => denial, System.TimeSpan.FromHours(1));
            EphemeralSeatRenewal.RenewNow(id);
            Assert.False(EphemeralSeatRenewal.IsTracked(id));
            Assert.True(EphemeralSeatRenewal.IsDenied(id)); // recorded for every validator of the key
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
            EphemeralSeatRenewal.ClearDenial(id);
        }
    }

    [Fact]
    public void Renewal_CallbacksNeverOverlap()
    {
        string id = RenewalId();
        using var entered = new System.Threading.ManualResetEventSlim();
        using var release = new System.Threading.ManualResetEventSlim();
        try
        {
            EphemeralSeatRenewal.Track(id, () =>
            {
                entered.Set();
                release.Wait(System.TimeSpan.FromSeconds(30));
                return LicenseKeyStatus.Active;
            }, System.TimeSpan.FromHours(1));

            var first = System.Threading.Tasks.Task.Run(() => EphemeralSeatRenewal.RenewNow(id));
            Assert.True(entered.Wait(System.TimeSpan.FromSeconds(30)));
            Assert.False(EphemeralSeatRenewal.RenewNow(id)); // the first renewal is still running
            release.Set();
            Assert.True(first.Wait(System.TimeSpan.FromSeconds(30)) && first.Result);
        }
        finally
        {
            release.Set();
            EphemeralSeatRenewal.Stop(id);
        }
    }

    [Fact]
    public void Renewal_RunsOnItsTimerWithoutAnyCaller()
    {
        string id = RenewalId();
        int calls = 0;
        using var renewedTwice = new System.Threading.ManualResetEventSlim();
        try
        {
            EphemeralSeatRenewal.Track(id, () =>
            {
                if (System.Threading.Interlocked.Increment(ref calls) >= 2) renewedTwice.Set();
                return LicenseKeyStatus.Active;
            }, System.TimeSpan.FromMilliseconds(20));

            Assert.True(renewedTwice.Wait(System.TimeSpan.FromSeconds(30)), "the timer did not renew the seat");
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
        }

        int afterStop = System.Threading.Volatile.Read(ref calls);
        System.Threading.Thread.Sleep(200);
        Assert.True(System.Threading.Volatile.Read(ref calls) <= afterStop + 1, "renewal continued after Stop");
    }

    [Fact]
    public void Renewal_IntervalIsWellInsideTheMinimumLease()
    {
        // The server enforces ephemeral_activation_lease >= 1 hour; two renewals must fit in it.
        Assert.True(EphemeralSeatRenewal.RenewalInterval <= System.TimeSpan.FromMinutes(30));
    }

    [Fact]
    public void Renewal_FatalRuntimeErrorsPropagate()
    {
        // Only non-fatal failures count as "server unreachable"; an out-of-memory condition is not swallowed.
        string id = RenewalId();
        try
        {
            EphemeralSeatRenewal.Track(id, () => throw new System.OutOfMemoryException(), System.TimeSpan.FromHours(1));
            Assert.Throws<System.OutOfMemoryException>(() => EphemeralSeatRenewal.RenewNow(id));
            Assert.True(EphemeralSeatRenewal.IsTracked(id));
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
        }
    }

    [Theory]
    [InlineData(typeof(System.OutOfMemoryException), true)]
    [InlineData(typeof(System.AccessViolationException), true)]
    [InlineData(typeof(System.Net.WebException), false)]
    [InlineData(typeof(System.TimeoutException), false)]
    [InlineData(typeof(System.IO.IOException), false)]
    [InlineData(typeof(System.Text.Json.JsonException), false)]
    public void Outage_ClassificationSharedByValidationAndRenewalLetsOnlyFatalErrorsThrough(System.Type type, bool fatal)
    {
        // LicenseValidator.Validate and the seat renewal both treat a non-fatal failure as an unreachable server and let
        // a fatal runtime error propagate; both filter on this one classification.
        var ex = Assert.IsAssignableFrom<System.Exception>(System.Activator.CreateInstance(type));
        Assert.Equal(fatal, EphemeralSeatRenewal.IsFatal(ex));
    }

    [Fact]
    public void Renewal_StoppedRenewalNeverTicks()
    {
        // Stop releases the timer: a renewal stopped before its first tick never calls the server.
        string id = RenewalId();
        int calls = 0;
        EphemeralSeatRenewal.Track(id, () =>
        {
            System.Threading.Interlocked.Increment(ref calls);
            return LicenseKeyStatus.Active;
        }, System.TimeSpan.FromMilliseconds(100));
        EphemeralSeatRenewal.Stop(id);

        System.Threading.Thread.Sleep(400);
        Assert.Equal(0, System.Threading.Volatile.Read(ref calls));
        Assert.False(EphemeralSeatRenewal.IsTracked(id));
        Assert.True(EphemeralSeatRenewal.Track(id, () => LicenseKeyStatus.Active, System.TimeSpan.FromHours(1)));
        EphemeralSeatRenewal.Stop(id);
    }
}
