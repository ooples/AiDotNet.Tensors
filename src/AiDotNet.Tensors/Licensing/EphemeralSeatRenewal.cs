using System;
using System.Collections.Concurrent;
using System.Threading;

namespace AiDotNet.Tensors.Licensing;

/// <summary>
/// Keeps an ephemeral seat leased while the process runs: after a successful online validation in ephemeral mode, a
/// background timer revalidates every <see cref="RenewalInterval"/>. Port of the main SDK's renewal
/// (ooples/AiDotNet#2856).
/// </summary>
/// <remarks>
/// <para><b>Why:</b> an ephemeral seat is a short lease (2 hours by default, server-side) that the server extends on
/// each validation. A process that validates once and then computes for hours would otherwise lose its seat to another
/// machine. One renewal per key and server, never overlapping; disposed on process exit. A definitive denial stops the
/// renewal; an unreachable server does not.</para>
/// </remarks>
internal static class EphemeralSeatRenewal
{
    internal static readonly TimeSpan RenewalInterval = TimeSpan.FromMinutes(30);

    private static readonly ConcurrentDictionary<string, Renewal> Renewals = new(StringComparer.Ordinal);

    // Definitive denials a background renewal received, by renewal id. Every validator of the key consults them
    // before it reuses a cached Active result or falls back to a grace window, so a seat lost in the background is
    // not hidden behind a cached Active. A later successful online validation clears the denial.
    private static readonly ConcurrentDictionary<string, LicenseKeyStatus> Denials = new(StringComparer.Ordinal);

    static EphemeralSeatRenewal()
    {
        AppDomain.CurrentDomain.ProcessExit += (_, _) => StopAll();
    }

    /// <summary>Starts renewing <paramref name="licenseKey"/>'s seat when this process holds an ephemeral one.</summary>
    internal static void TrackIfEphemeral(AiDotNetTensorsLicenseKey licenseKey)
    {
        if (licenseKey is null) throw new ArgumentNullException(nameof(licenseKey));
        if (LicenseSeatIdentity.GetSeatMode() != LicenseSeatMode.Ephemeral) return;
        if (licenseKey.ServerUrl is { } url && url.Trim().Length == 0) return; // offline-only: no server seat
        if (LicensingOfflineMode.IsEnabled) return; // AIDOTNET_LICENSE_OFFLINE: no server seat either

        // A fresh validator per renewal, so its cached result cannot answer instead of the server.
        Track(RenewalIdFor(licenseKey), () => new LicenseValidator(licenseKey).Validate().Status, RenewalInterval);
    }

    /// <summary>Starts a renewal under <paramref name="id"/>; false when one is already running.</summary>
    internal static bool Track(string id, Func<LicenseKeyStatus> renew, TimeSpan interval)
    {
        if (id is null) throw new ArgumentNullException(nameof(id));
        if (renew is null) throw new ArgumentNullException(nameof(renew));
        if (interval <= TimeSpan.Zero) throw new ArgumentOutOfRangeException(nameof(interval));
        if (Renewals.ContainsKey(id)) return false;

        // A renewal owns nothing until Start creates its timer, so one that loses the race is simply dropped.
        var renewal = new Renewal(id, renew);
        if (!Renewals.TryAdd(id, renewal)) return false;

        bool started = false;
        try
        {
            renewal.Start(interval);
            started = true;
            return true;
        }
        finally
        {
            // Start threw: untrack exactly this renewal (never a later one under the same id).
            if (!started)
            {
                ((System.Collections.Generic.ICollection<System.Collections.Generic.KeyValuePair<string, Renewal>>)Renewals)
                    .Remove(new System.Collections.Generic.KeyValuePair<string, Renewal>(id, renewal));
            }
        }
    }

    internal static bool IsTracked(string id) => Renewals.ContainsKey(id);

    /// <summary>The definitive denial a background renewal of <paramref name="licenseKey"/> received, if any.</summary>
    internal static bool TryGetDenial(AiDotNetTensorsLicenseKey licenseKey, out LicenseKeyStatus status)
    {
        if (licenseKey is null) throw new ArgumentNullException(nameof(licenseKey));
        status = default;
        return !Denials.IsEmpty && Denials.TryGetValue(RenewalIdFor(licenseKey), out status);
    }

    /// <summary>Forgets a recorded renewal denial: the server has since accepted the key.</summary>
    internal static void ClearDenial(AiDotNetTensorsLicenseKey licenseKey)
    {
        if (licenseKey is null) throw new ArgumentNullException(nameof(licenseKey));
        if (!Denials.IsEmpty) ClearDenial(RenewalIdFor(licenseKey));
    }

    internal static void ClearDenial(string id) => Denials.TryRemove(id, out _);

    internal static bool IsDenied(string id) => Denials.ContainsKey(id);

    /// <summary>Runs one renewal of <paramref name="id"/> now (tests); false when none is tracked or one is running.</summary>
    internal static bool RenewNow(string id) => Renewals.TryGetValue(id, out var renewal) && renewal.Renew();

    internal static void Stop(string id)
    {
        if (Renewals.TryRemove(id, out var renewal)) renewal.Cancel();
    }

    private static void StopAll()
    {
        foreach (var id in Renewals.Keys) Stop(id);
    }

    // The key itself is never part of an id that could be logged: only its hash.
    internal static string RenewalIdFor(AiDotNetTensorsLicenseKey licenseKey)
    {
        byte[] hash;
        using (var sha = System.Security.Cryptography.SHA256.Create())
        {
            hash = sha.ComputeHash(System.Text.Encoding.UTF8.GetBytes(licenseKey.Key + "\n" + (licenseKey.ServerUrl ?? string.Empty)));
        }

        return BitConverter.ToString(hash).Replace("-", string.Empty);
    }

    // Runtime failures no caller can recover from: never treated as an unreachable license server.
    internal static bool IsFatal(Exception ex) =>
        ex is OutOfMemoryException || ex is StackOverflowException || ex is AccessViolationException
            || ex is ThreadAbortException;

    private static bool IsDefinitiveDenial(LicenseKeyStatus status) =>
        status == LicenseKeyStatus.Revoked || status == LicenseKeyStatus.Expired || status == LicenseKeyStatus.Invalid
            || status == LicenseKeyStatus.SeatLimitReached;

    private sealed class Renewal
    {
        private readonly string _id;
        private readonly Func<LicenseKeyStatus> _renew;
        private readonly object _timerGate = new();
        private Timer? _timer;
        private int _running;
        private int _cancelled;

        public Renewal(string id, Func<LicenseKeyStatus> renew)
        {
            _id = id;
            _renew = renew;
        }

        public void Start(TimeSpan interval)
        {
            // The renewal owns its timer: it replaces (and releases) any earlier one, and Cancel releases it.
            var timer = new Timer(_ => Renew(), null, interval, interval);
            Timer? replaced;
            lock (_timerGate)
            {
                replaced = _timer;
                _timer = timer;
            }
            replaced?.Dispose();

            // Stopped while starting (Stop ran between registration and here): release the timer just created.
            if (Volatile.Read(ref _cancelled) != 0) Cancel();
        }

        public bool Renew()
        {
            if (Interlocked.CompareExchange(ref _running, 1, 0) != 0) return false;
            try
            {
                LicenseKeyStatus status;
                try
                {
                    status = _renew();
                }
                catch (Exception ex) when (!IsFatal(ex))
                {
                    // Any non-fatal failure of a renewal (network, TLS, a malformed reply, ...) is treated like an
                    // unreachable server: the next tick tries again. Fatal runtime errors propagate.
                    System.Diagnostics.Trace.TraceWarning("EphemeralSeatRenewal: renewal failed: " + ex.GetType().Name);
                    return true;
                }

                if (IsDefinitiveDenial(status))
                {
                    System.Diagnostics.Trace.TraceWarning(
                        "EphemeralSeatRenewal: the license server denied the seat renewal (" + status + "); renewal stopped.");
                    Denials[_id] = status;
                    Stop(_id);
                }

                return true;
            }
            finally
            {
                Volatile.Write(ref _running, 0);
            }
        }

        /// <summary>Stops and releases the timer; a renewal that was never started has none.</summary>
        public void Cancel()
        {
            Volatile.Write(ref _cancelled, 1);
            Timer? timer;
            lock (_timerGate)
            {
                timer = _timer;
                _timer = null;
            }
            timer?.Dispose();
        }
    }
}
