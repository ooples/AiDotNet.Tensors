using System;
using System.Security.Cryptography;
using System.Text;
using AiDotNet.Tensors.Licensing;
using Xunit;

namespace AiDotNet.Tensors.Tests.Licensing;

/// <summary>
/// The Tensors validator against the deployed validate-license contract (ooples/AiDotNet
/// website/supabase/functions/validate-license and validate_license_key): it must send <c>machine_id_hash</c> (the
/// function answers 400 <c>missing_fields</c> without it) and read <c>{ valid, error, ... }</c>, mapped as the main
/// SDK's LicenseValidator.ParseResponse maps it.
/// </summary>
public class LicenseValidatorServerContractTests
{
    [Fact]
    public void RequestBody_CarriesTheFieldsTheServerRequires()
    {
        var key = new AiDotNetTensorsLicenseKey("AIDN-TEST-0123456789abcdef") { EnableTelemetry = false };
        var body = new LicenseValidator(key).BuildRequestBody("nonce-1");

        Assert.Equal("AIDN-TEST-0123456789abcdef", body["license_key"]);
        Assert.Equal(TensorsMachineFingerprint.GetMachineIdHash(), body["machine_id_hash"]);
        Assert.Equal("AiDotNet.Tensors", body["package"]);
        Assert.Equal(LicenseSeatIdentity.ToWireValue(LicenseSeatIdentity.GetSeatMode()), body["seat_mode"]);
        Assert.Equal("nonce-1", body["nonce"]);
        Assert.False(body.ContainsKey("hostname"));
        Assert.False(body.ContainsKey("os_description"));
    }

    [Fact]
    public void RequestBody_WithTelemetry_CarriesHostnameAndOs()
    {
        var key = new AiDotNetTensorsLicenseKey("AIDN-TEST-0123456789abcdef") { EnableTelemetry = true };
        var body = new LicenseValidator(key).BuildRequestBody("n");
        Assert.True(body.ContainsKey("hostname"));
        Assert.True(body.ContainsKey("os_description"));
    }

    [Fact]
    public void MachineIdHash_IsTheMainSdkHash()
    {
        // AiDotNet LicenseValidator.GetMachineIdHash(): SHA-256 hex of "license-validation:" + MachineFingerprint.GetMachineId().
        byte[] hash;
        using (var sha = SHA256.Create())
            hash = sha.ComputeHash(Encoding.UTF8.GetBytes("license-validation:" + TensorsMachineFingerprint.GetMachineId()));
        var sb = new StringBuilder(hash.Length * 2);
        foreach (byte b in hash) sb.Append(b.ToString("x2"));

        string expected = sb.ToString();
        Assert.Equal(64, expected.Length);
        Assert.Equal(expected, TensorsMachineFingerprint.GetMachineIdHash());
    }

    [Fact]
    public void Valid_IsActive_WithTierAndCapabilities()
    {
        const string json = """
        {"valid":true,"tier":"professional","capabilities":["tensors:save","tensors:load","model:save","model:load"],
         "license_id":"11111111-1111-1111-1111-111111111111","activation_id":"22222222-2222-2222-2222-222222222222",
         "message":"License validated (existing activation)."}
        """;
        var r = LicenseValidator.ParseResponse(json, 200);
        Assert.Equal(LicenseKeyStatus.Active, r.Status);
        Assert.Equal("professional", r.Tier);
        Assert.True(r.HasCapability("tensors:save"));
        Assert.Equal("License validated (existing activation).", r.Message);
    }

    [Theory]
    [InlineData("invalid_key", LicenseKeyStatus.Invalid)]
    [InlineData("license_expired", LicenseKeyStatus.Expired)]
    [InlineData("license_revoked", LicenseKeyStatus.Revoked)]
    [InlineData("license_suspended", LicenseKeyStatus.Revoked)]
    [InlineData("activation_limit", LicenseKeyStatus.SeatLimitReached)]
    [InlineData("something_new", LicenseKeyStatus.Invalid)]
    public void Denial_403_MapsTheServerErrorCode(string error, LicenseKeyStatus expected)
    {
        string json = "{\"valid\":false,\"error\":\"" + error + "\",\"message\":\"denied\"}";
        var r = LicenseValidator.ParseResponse(json, 403);
        Assert.Equal(expected, r.Status);
        Assert.Equal("denied", r.Message);
        Assert.Empty(r.Capabilities);
    }

    [Fact]
    public void MissingFields_400_IsInvalid_WithTheServerMessage()
    {
        const string json = """{"valid":false,"error":"missing_fields","message":"license_key and machine_id_hash are required."}""";
        var r = LicenseValidator.ParseResponse(json, 400);
        Assert.Equal(LicenseKeyStatus.Invalid, r.Status);
        Assert.Equal("license_key and machine_id_hash are required.", r.Message);
    }

    [Theory]
    [InlineData("{\"valid\":false,\"error\":\"server_error\",\"message\":\"License validation failed. Please try again.\"}", 500)]
    [InlineData("{\"valid\":false,\"error\":\"server_configuration_error\"}", 500)]
    [InlineData("{}", 503)]
    [InlineData("<html>Bad Gateway</html>", 502)]
    public void ServerFailure_IsValidationPending(string body, int status)
    {
        var r = LicenseValidator.ParseResponse(body, status);
        Assert.Equal(LicenseKeyStatus.ValidationPending, r.Status);
    }

    [Fact]
    public void NonJson_4xx_IsInvalid_NamingTheStatus()
    {
        var r = LicenseValidator.ParseResponse("Not Found", 404);
        Assert.Equal(LicenseKeyStatus.Invalid, r.Status);
        Assert.Contains("HTTP 404", r.Message);
    }

    [Fact]
    public void Renewal_TracksOncePerId_AndRenewsUntilADefinitiveDenial()
    {
        string id = "contract-test-" + Guid.NewGuid().ToString("N");
        int calls = 0;
        var next = LicenseKeyStatus.ValidationPending;
        try
        {
            Assert.True(EphemeralSeatRenewal.Track(id, () => { calls++; return next; }, TimeSpan.FromHours(1)));
            Assert.False(EphemeralSeatRenewal.Track(id, () => LicenseKeyStatus.Active, TimeSpan.FromHours(1)));

            // An unreachable server keeps the renewal going.
            Assert.True(EphemeralSeatRenewal.RenewNow(id));
            Assert.True(EphemeralSeatRenewal.IsTracked(id));

            next = LicenseKeyStatus.Active;
            Assert.True(EphemeralSeatRenewal.RenewNow(id));
            Assert.True(EphemeralSeatRenewal.IsTracked(id));

            next = LicenseKeyStatus.SeatLimitReached;
            Assert.True(EphemeralSeatRenewal.RenewNow(id));
            Assert.False(EphemeralSeatRenewal.IsTracked(id));
            Assert.Equal(3, calls);
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
            EphemeralSeatRenewal.ClearDenial(id);
        }
    }

    [Fact]
    public void Renewal_ThrowingRenewal_KeepsTheSeatTracked()
    {
        string id = "contract-test-" + Guid.NewGuid().ToString("N");
        try
        {
            Assert.True(EphemeralSeatRenewal.Track(id, () => throw new InvalidOperationException("offline"), TimeSpan.FromHours(1)));
            Assert.True(EphemeralSeatRenewal.RenewNow(id));
            Assert.True(EphemeralSeatRenewal.IsTracked(id));
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
        }
    }
}
