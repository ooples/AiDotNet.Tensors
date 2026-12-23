using System;
using System.IO;
using System.Net;
#if NET5_0_OR_GREATER
using System.Net.Http;
#endif
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.DirectGpu.Telemetry;
using AiDotNet.Tensors.Helpers.Autotune;
using AiDotNet.Tensors.Licensing;
using Xunit;

namespace AiDotNet.Tensors.Tests.Licensing;

/// <summary>
/// AIDOTNET_LICENSE_OFFLINE in the tensor layer: validation never opens a connection and never reports a key valid,
/// and telemetry stays off. The validator is pointed at a loopback listener that answers "valid" and counts
/// connections, so a request that slipped out would show up both in the count and in the status. Runs in the
/// non-parallel PersistenceGuard collection because the switch is a process-wide environment variable.
/// </summary>
[Collection("PersistenceGuard")]
public sealed class LicensingOfflineModeTests : IDisposable
{
    private const string ServerKey = "AIDN-PROD-COMMUNITY-0123456789abcdef0123456789abcdef";
    private readonly string? _previousOffline = Environment.GetEnvironmentVariable(LicensingOfflineMode.EnvVarName);
    private readonly string? _previousTelemetry = Environment.GetEnvironmentVariable("AIDOTNET_TELEMETRY");

    public void Dispose()
    {
        LicensingOptions.OfflineOnlyOption.Clear();
        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, _previousOffline);
        Environment.SetEnvironmentVariable("AIDOTNET_TELEMETRY", _previousTelemetry);
    }

    [Theory]
    [InlineData(null, false)]
    [InlineData("", false)]
    [InlineData("  ", false)]
    [InlineData("0", false)]
    [InlineData("false", false)]
    [InlineData("No", false)]
    [InlineData(" OFF ", false)]
    [InlineData("1", true)]
    [InlineData("true", true)]
    [InlineData("yes", true)]
    [InlineData("on", true)]
    [InlineData("ture", true)] // a typo keeps the machine offline: fails closed
    public void IsEnabledValue_OnlyExplicitOffValuesDisable(string? value, bool expected)
    {
        Assert.Equal(expected, LicensingOfflineMode.IsEnabledValue(value));
    }

    [Fact]
    public void TypedOption_TurnsOfflineOn_AndWinsOverTheVariable()
    {
        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, "0");
        Assert.False(LicensingOfflineMode.IsEnabled);

        LicensingOptions.OfflineOnly = true;
        Assert.True(LicensingOfflineMode.IsEnabled);
        Assert.Throws<InvalidOperationException>(() => LicensingOfflineMode.ThrowIfEnabled("https://example.invalid/x"));

        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, "1");
        LicensingOptions.OfflineOnly = false;
        Assert.False(LicensingOfflineMode.IsEnabled);

        LicensingOptions.OfflineOnlyOption.Clear();
        Assert.True(LicensingOfflineMode.IsEnabled);
    }

    [Fact]
    public void ServerKey_Offline_IsNotActive_AndOpensNoConnection()
    {
        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, "1");
        using var server = new CountingServer();
        var key = new AiDotNetTensorsLicenseKey(ServerKey) { ServerUrl = server.Url, EnableTelemetry = false };

        var result = new LicenseValidator(key).Validate();

        Assert.NotEqual(LicenseKeyStatus.Active, result.Status);
        Assert.Equal(LicenseKeyStatus.ValidationPending, result.Status);
        Assert.Equal(0, server.Connections);
    }

    [Fact]
    public void ServerKey_Online_ReachesTheServer()
    {
        // Control for the test above: with the switch off the same key reaches the same listener, so the zero
        // connections there come from the switch.
        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, "0");
        using var server = new CountingServer();
        var key = new AiDotNetTensorsLicenseKey(ServerKey) { ServerUrl = server.Url, EnableTelemetry = false };

        new LicenseValidator(key).Validate();

        Assert.True(server.WaitForConnection(TimeSpan.FromSeconds(30)));
    }

    [Fact]
    public void SameValidator_DoesNotServeACachedOnlineResultOffline()
    {
        using var server = new CountingServer();
        var validator = new LicenseValidator(
            new AiDotNetTensorsLicenseKey(ServerKey) { ServerUrl = server.Url, EnableTelemetry = false });

        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, "0");
        Assert.Equal(LicenseKeyStatus.Active, validator.Validate().Status);

        // The online Active is cached for the grace period; once the machine is switched offline it must not be
        // served, because offline mode never grants a server key.
        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, "1");
        Assert.Equal(LicenseKeyStatus.ValidationPending, validator.Validate().Status);
    }

    [Fact]
    public void ThrowIfEnabled_RefusesOffline_AndNamesOnlyTheHost()
    {
        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, "1");
        var ex = Assert.Throws<InvalidOperationException>(() =>
            LicensingOfflineMode.ThrowIfEnabled("https://license.example.test/functions/v1/get-revocations?k=secret"));
        Assert.Contains("license.example.test", ex.Message, StringComparison.Ordinal);
        Assert.DoesNotContain("secret", ex.Message, StringComparison.Ordinal);

        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, null);
        LicensingOfflineMode.ThrowIfEnabled("https://license.example.test/x"); // no throw when off
    }

    [Fact]
    public void Telemetry_OptIn_IsOverriddenOffline()
    {
        Environment.SetEnvironmentVariable("AIDOTNET_TELEMETRY", "true");
        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, null);
        bool before = TelemetryOptions.Enabled;

        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, "1");
        Assert.False(TelemetryOptions.Enabled);

        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, null);
        Assert.Equal(before, TelemetryOptions.Enabled);
    }

#if NET5_0_OR_GREATER // SupabaseGpuTuningExchange and SupabaseTelemetryClient are compiled only for .NET 5+.
    [Fact]
    public void TuningExchange_CreatedOnline_StopsRequestingOnceOfflineIsOn()
    {
        // The exchange reads the opt-in when it is created; offline mode turned on later must still stop every request.
        Environment.SetEnvironmentVariable("AIDOTNET_TELEMETRY", "true");
        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, null);
        var handler = new CountingHandler();
        using var exchange = new SupabaseGpuTuningExchange(enabled: true, url: "https://tuning.invalid",
            key: "test-key", clientHash: "hash", httpClient: new HttpClient(handler));
        Assert.True(exchange.IsEnabled);
        exchange.Fetch("model", "gemm", "kernel", "shape");
        Assert.Equal(1, handler.Requests);

        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, "1");
        Assert.False(exchange.IsEnabled);
        Assert.Empty(exchange.Fetch("model", "gemm", "kernel", "shape"));
        exchange.Publish(new GpuTuningProfile { ModelKey = "model", Category = "gemm" });
        Assert.Equal(1, handler.Requests);
    }

    [Fact]
    public void TelemetryClient_CreatedOnline_IsDisabledOnceOfflineIsOn()
    {
        // Every request path (tuning results, profiles, exceptions, opt-out status) checks IsEnabled first.
        Environment.SetEnvironmentVariable("AIDOTNET_TELEMETRY", "true");
        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, null);
        using var client = new SupabaseTelemetryClient(enabled: true, supabaseUrl: "https://telemetry.invalid",
            supabaseKey: "test-key");
        Assert.True(client.IsEnabled);

        Environment.SetEnvironmentVariable(LicensingOfflineMode.EnvVarName, "1");
        Assert.False(client.IsEnabled);
    }

    /// <summary>Counts requests and answers each with an empty JSON array, without touching the network.</summary>
    private sealed class CountingHandler : HttpMessageHandler
    {
        private int _requests;

        public int Requests => Volatile.Read(ref _requests);

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Interlocked.Increment(ref _requests);
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("[]", Encoding.UTF8, "application/json"),
            });
        }
    }
#endif

    /// <summary>A loopback HTTP endpoint that counts accepted connections and answers each with a valid-license body.</summary>
    private sealed class CountingServer : IDisposable
    {
        private readonly TcpListener _listener;
        private readonly CancellationTokenSource _stop = new();
        private readonly ManualResetEventSlim _connected = new(false);
        private int _connections;

        public CountingServer()
        {
            _listener = new TcpListener(IPAddress.Loopback, 0);
            _listener.Start();
            Url = "http://127.0.0.1:" + ((IPEndPoint)_listener.LocalEndpoint).Port + "/functions/v1/validate-license";
            _ = Task.Run(AcceptLoop);
        }

        public string Url { get; }

        public int Connections => Volatile.Read(ref _connections);

        public bool WaitForConnection(TimeSpan timeout) => _connected.Wait(timeout);

        private async Task AcceptLoop()
        {
            while (!_stop.IsCancellationRequested)
            {
                TcpClient client;
                try
                {
                    client = await _listener.AcceptTcpClientAsync().ConfigureAwait(false);
                }
                catch (ObjectDisposedException)
                {
                    return;
                }
                catch (SocketException)
                {
                    return;
                }

                Interlocked.Increment(ref _connections);
                _connected.Set();
                using (client)
                {
                    try
                    {
                        var stream = client.GetStream();
                        if (!await ReadPostAsync(stream).ConfigureAwait(false)) continue;
                        byte[] body = Encoding.UTF8.GetBytes("{\"valid\":true,\"tier\":\"professional\"}");
                        byte[] head = Encoding.ASCII.GetBytes(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + body.Length +
                            "\r\nConnection: close\r\n\r\n");
                        await stream.WriteAsync(head, 0, head.Length).ConfigureAwait(false);
                        await stream.WriteAsync(body, 0, body.Length).ConfigureAwait(false);
                    }
                    catch (IOException)
                    {
                        // The client may close first.
                    }
                }
            }
        }

        // HttpWebRequest can send the headers separately and wait for 100 Continue. Closing with
        // unread POST bytes can reset the socket and turn a valid response into an apparent outage.
        private static async Task<bool> ReadPostAsync(NetworkStream stream)
        {
            var buffer = new byte[8192];
            int used = 0;
            while (used < buffer.Length)
            {
                int count = await stream.ReadAsync(buffer, used, buffer.Length - used).ConfigureAwait(false);
                if (count == 0) return false;
                used += count;
                string headers = Encoding.ASCII.GetString(buffer, 0, used);
                int end = headers.IndexOf("\r\n\r\n", StringComparison.Ordinal);
                if (end < 0) continue;

                int length = -1;
                foreach (string line in headers.Substring(0, end).Split('\n'))
                {
                    if (line.StartsWith("Content-Length:", StringComparison.OrdinalIgnoreCase))
                        length = int.Parse(line.Substring("Content-Length:".Length), System.Globalization.CultureInfo.InvariantCulture);
                    if (line.Trim().Equals("Expect: 100-continue", StringComparison.OrdinalIgnoreCase))
                    {
                        byte[] ack = Encoding.ASCII.GetBytes("HTTP/1.1 100 Continue\r\n\r\n");
                        await stream.WriteAsync(ack, 0, ack.Length).ConfigureAwait(false);
                    }
                }
                if (length < 0) return false;
                int remaining = length - (used - end - 4);
                while (remaining > 0)
                {
                    count = await stream.ReadAsync(buffer, 0, Math.Min(remaining, buffer.Length)).ConfigureAwait(false);
                    if (count == 0) return false;
                    remaining -= count;
                }
                return true;
            }
            return false;
        }

        public void Dispose()
        {
            _stop.Cancel();
            _listener.Stop();
            _connected.Dispose();
            _stop.Dispose();
        }
    }
}
