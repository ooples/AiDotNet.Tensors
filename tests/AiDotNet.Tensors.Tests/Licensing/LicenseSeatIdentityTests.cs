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
}
