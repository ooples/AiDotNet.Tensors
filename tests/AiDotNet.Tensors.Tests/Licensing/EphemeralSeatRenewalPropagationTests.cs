// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Licensing;
using Xunit;

namespace AiDotNet.Tensors.Tests.Licensing;

/// <summary>
/// A background seat renewal that the server denies must not be hidden behind a long-lived validator's cached Active
/// result (PersistenceGuard keeps one validator per key). Runs against a loopback license server; serial with the
/// other licensing tests because renewal state is process-wide.
/// </summary>
[Collection("PersistenceGuard")]
public class EphemeralSeatRenewalPropagationTests
{
    private const string ValidJson = "{\"valid\":true,\"tier\":\"enterprise\",\"capabilities\":[\"tensors:save\",\"tensors:load\"]}";

    [Fact(Timeout = 60000)]
    public async Task RenewalDenial_IsNotHiddenBehindACachedActive()
    {
        using var server = new LoopbackLicenseServer(ValidJson);
        var key = new AiDotNetTensorsLicenseKey("aidn.test12345678.abcdefghijklmnop")
        {
            ServerUrl = server.ValidateUrl,
            OfflineGracePeriod = TimeSpan.FromDays(7),
            EnableTelemetry = false,
        };
        string id = EphemeralSeatRenewal.RenewalIdFor(key);

        void RenewalAnswers(LicenseKeyStatus status)
        {
            // Replaces any renewal a successful validation started on a CI runner (ephemeral seat mode).
            EphemeralSeatRenewal.Stop(id);
            EphemeralSeatRenewal.Track(id, () => status, TimeSpan.FromHours(1));
            Assert.True(EphemeralSeatRenewal.RenewNow(id));
        }

        try
        {
            var validator = new LicenseValidator(key);
            Assert.Equal(LicenseKeyStatus.Active, (await Task.Run(() => validator.Validate())).Status);
            Assert.Equal(1, server.ValidateCalls);

            // A renewal that only failed to reach the server records nothing: the cached Active is reused.
            RenewalAnswers(LicenseKeyStatus.ValidationPending);
            Assert.Equal(LicenseKeyStatus.Active, validator.Validate().Status);
            Assert.Equal(1, server.ValidateCalls);

            // A definitive renewal denial: the next check asks the server instead of reusing the cached Active, and
            // the server accepting the key clears the denial.
            RenewalAnswers(LicenseKeyStatus.SeatLimitReached);
            Assert.True(EphemeralSeatRenewal.IsDenied(id));
            Assert.Equal(LicenseKeyStatus.Active, (await Task.Run(() => validator.Validate())).Status);
            Assert.Equal(2, server.ValidateCalls);
            Assert.False(EphemeralSeatRenewal.IsDenied(id));

            // Denied again and the server unreachable: the denial wins over the cached Active and its grace window.
            RenewalAnswers(LicenseKeyStatus.SeatLimitReached);
            server.Up = false;
            Assert.Equal(LicenseKeyStatus.SeatLimitReached, (await Task.Run(() => validator.Validate())).Status);
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
            EphemeralSeatRenewal.ClearDenial(id);
        }
    }

    /// <summary>
    /// A minimal HTTP/1.1 server on 127.0.0.1: validate-license answers <c>validJson</c> (counted), every other path
    /// 404. While <see cref="Up"/> is false it drops each connection unanswered, like an unreachable server.
    /// </summary>
    private sealed class LoopbackLicenseServer : IDisposable
    {
        private readonly TcpListener _listener = new(IPAddress.Loopback, 0);
        private readonly string _validJson;
        private int _validateCalls;

        public LoopbackLicenseServer(string validJson)
        {
            _validJson = validJson;
            _listener.Start();
            ValidateUrl = "http://127.0.0.1:" + ((IPEndPoint)_listener.LocalEndpoint).Port + "/functions/v1/validate-license";
            _ = Task.Run(AcceptLoopAsync);
        }

        public string ValidateUrl { get; }

        public volatile bool Up = true;

        public int ValidateCalls => Volatile.Read(ref _validateCalls);

        public void Dispose() => _listener.Stop();

        private async Task AcceptLoopAsync()
        {
            while (true)
            {
                TcpClient client;
                try { client = await _listener.AcceptTcpClientAsync().ConfigureAwait(false); }
                catch (ObjectDisposedException) { return; }
                catch (SocketException) { return; }
                catch (InvalidOperationException) { return; }
                _ = Task.Run(() => ServeAsync(client));
            }
        }

        private async Task ServeAsync(TcpClient client)
        {
            using (client)
            {
                try
                {
                    using var stream = client.GetStream();
                    if (!Up) return; // dropped unanswered
                    using var reader = new StreamReader(stream, Encoding.ASCII, false, 1, leaveOpen: true);
                    string requestLine = await reader.ReadLineAsync().ConfigureAwait(false) ?? string.Empty;
                    int contentLength = 0;
                    bool expectContinue = false;
                    string? header;
                    while (!string.IsNullOrEmpty(header = await reader.ReadLineAsync().ConfigureAwait(false)))
                    {
                        if (header!.StartsWith("Content-Length:", StringComparison.OrdinalIgnoreCase))
                            int.TryParse(header.Substring("Content-Length:".Length).Trim(), out contentLength);
                        else if (header.StartsWith("Expect:", StringComparison.OrdinalIgnoreCase)
                            && header.IndexOf("100-continue", StringComparison.OrdinalIgnoreCase) >= 0)
                            expectContinue = true;
                    }

                    if (expectContinue) await WriteAsync(stream, "HTTP/1.1 100 Continue\r\n\r\n").ConfigureAwait(false);
                    var body = new char[contentLength];
                    int read = 0;
                    while (read < contentLength)
                    {
                        int n = await reader.ReadAsync(body, read, contentLength - read).ConfigureAwait(false);
                        if (n == 0) break;
                        read += n;
                    }

                    string path = requestLine.Split(' ').Length > 1 ? requestLine.Split(' ')[1] : string.Empty;
                    string response;
                    if (path.EndsWith("/validate-license", StringComparison.Ordinal))
                    {
                        Interlocked.Increment(ref _validateCalls);
                        response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                            + Encoding.UTF8.GetByteCount(_validJson) + "\r\nConnection: close\r\n\r\n" + _validJson;
                    }
                    else
                    {
                        response = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    }

                    await WriteAsync(stream, response).ConfigureAwait(false);
                }
                catch (IOException)
                {
                    // The client gave up on this connection; nothing to answer.
                }
            }
        }

        private static Task WriteAsync(Stream stream, string text)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(text);
            return stream.WriteAsync(bytes, 0, bytes.Length);
        }
    }
}
