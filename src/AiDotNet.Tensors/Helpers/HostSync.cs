using AiDotNet.Tensors.Helpers;
using System;
using System.Runtime.CompilerServices;
using System.Threading;

namespace AiDotNet.Tensors.Helpers;

/// <summary>Host storage that can carry a <see cref="HostSync"/> (a vector or matrix over a host array).</summary>
internal interface IHostSyncOwner
{
    /// <summary>This storage's sync state, created (and shared with every alias of its host array) on demand.</summary>
    HostSync GetOrCreateHostSync();

    /// <summary>This storage's sync state if it (or an alias of its host array) has one; never creates.</summary>
    HostSync? FindHostSync();
}

/// <summary>
/// Whether a host array holds current data, and how to make it current when the device holds the only valid copy
/// (PyTorch's rule: a tensor's data lives where it was produced; a host read downloads it once).
/// </summary>
/// <remarks>
/// <para>ONE state per host array, shared by every vector, matrix, tensor or segment view over that array, so an
/// alias can never read stale host data while another alias's device result is pending. The state is found
/// through a weak table keyed by the array (it lives exactly as long as the array) and cached on each owner, so a
/// repeated host read costs a field read, not a global lookup. A storage whose host array is not allocated yet
/// (GPU-resident lazy vector) keys its state by the storage object until the array appears.</para>
/// <para>Replaces the process-wide DeferredArrayMaterializer registry: no global dictionary or lock on the hot
/// path, one lock per storage, held across the download so a concurrent reader waits for the data instead of
/// reading a half-filled array. A newer registration replaces a pending older one (the newest device result is
/// the truth), and the pending download lives as long as the host array (never pins device memory past it).</para>
/// </remarks>
/// <summary>Why a storage's device data was released, described only when something reads it.</summary>
internal abstract class ReleaseNote
{
    internal abstract string Describe();

    /// <summary>Runs when something reads the released storage, just before the read throws. Each note decides what a
    /// failed read records (a last-use release retains its producer for the graph's next run).</summary>
    internal abstract void OnRead();
}

internal sealed class HostSync
{
    private readonly object _lock = new();
    private Action<object>? _pending;   // downloads the device copy into the host array
    private object? _pendingKey;        // the object the download was registered with (its callback's argument)
    private object? _released;          // device data freed without a host copy: host reads throw this (string or ReleaseNote)
    private bool _retained;             // exempt from PyTorch-style release of dead step intermediates
    private bool _downloading;          // a download is filling the host array: other readers wait on _lock
    private LinearAlgebra.VectorDeviceState? _device;

    /// <summary>
    /// The device copy of the WHOLE host array, shared by every storage that covers it (a result array later wrapped
    /// in a tensor, an alias, a lazy GPU vector before and after its array appears); null until one is bound.
    /// </summary>
    internal LinearAlgebra.VectorDeviceState? Device => Volatile.Read(ref _device);

    /// <summary>The whole-array device state, created on first use.</summary>
    internal LinearAlgebra.VectorDeviceState GetOrCreateDevice()
    {
        var device = Volatile.Read(ref _device);
        if (device is not null) return device;
        Interlocked.CompareExchange(ref _device, new LinearAlgebra.VectorDeviceState(), null);
        return _device!;
    }

    // array (or not-yet-backed storage) -> its state. Weak on the key: an entry disappears with its array.
    private static readonly ConditionalWeakTable<object, HostSync> s_byKey = new();
    // 0 until the first state exists: CPU-only processes never touch the table.
    private static int s_any;

    private static long s_materializeCount;
    private static long s_releaseCount;

    /// <summary>Device-to-host downloads performed since the last reset (each one is a real DtoH copy).</summary>
    public static long MaterializeCount => Volatile.Read(ref s_materializeCount);

    /// <summary>Pending downloads dropped by a PyTorch-style release since the last reset.</summary>
    public static long ReleaseCount => Volatile.Read(ref s_releaseCount);

    /// <summary>Resets <see cref="MaterializeCount"/> and <see cref="ReleaseCount"/> (test instrumentation).</summary>
    public static void ResetMaterializeCount()
    {
        Interlocked.Exchange(ref s_materializeCount, 0);
        Interlocked.Exchange(ref s_releaseCount, 0);
    }

    internal static bool AnyExists => Volatile.Read(ref s_any) != 0;

    /// <summary>
    /// Cheap pre-check before an <see cref="IsPending"/> lookup: false guarantees nothing is pending anywhere (no state
    /// exists yet); true only means a per-storage check is needed.
    /// </summary>
    internal static bool HasPendingMaterializations => AnyExists;

    /// <summary>The state shared by every storage over <paramref name="array"/>, created on demand.</summary>
    internal static HostSync ForArray([ReadOnlyOperand] object array)
    {
        MarkAny();
        return s_byKey.GetValue(array, static _ => new HostSync());
    }

    /// <summary>
    /// A state for a storage nothing else can alias (it has no host array yet), held only by that storage: no table
    /// entry, so its lifetime is the storage's at no per-entry cost. <see cref="Adopt"/> enters it in the table when
    /// the storage's array appears.
    /// </summary>
    internal static HostSync CreateUnshared()
    {
        MarkAny();
        return new HostSync();
    }

    // Read first: an unconditional write from every thread would bounce this line between their caches.
    private static void MarkAny()
    {
        if (Volatile.Read(ref s_any) == 0) Volatile.Write(ref s_any, 1);
    }

    /// <summary>The state of <paramref name="array"/> if one exists.</summary>
    internal static HostSync? FindForArray(object array)
        => AnyExists && s_byKey.TryGetValue(array, out var sync) ? sync : null;

    /// <summary>
    /// Forgets <paramref name="array"/>'s state entirely, as if the array had been collected: for an array that is
    /// handed to a new owner (<see cref="ResultBufferTracker"/> reuse). Every storage that cached the old state is dead
    /// by then, and the new owner must not inherit its pending download, released flag, retention or device binding.
    /// </summary>
    internal static void Forget(object array)
    {
        if (AnyExists) s_byKey.Remove(array);
    }

    /// <summary>
    /// Makes <paramref name="array"/> share <paramref name="sync"/> (a lazily backed storage just got its host
    /// array). An array that already has a state keeps it.
    /// </summary>
    internal static HostSync Adopt(object array, HostSync sync)
    {
        MarkAny();
        return s_byKey.GetValue(array, _ => sync);
    }

    /// <summary>
    /// The engine's device entry for this storage (an activation-cache entry: buffer, shape, backend), or null.
    /// Stored on the storage so a lookup is a field read and the entry lives exactly as long as the storage.
    /// </summary>
    internal object? DeviceEntry;

    /// <summary>The state of <paramref name="key"/> (a host array, vector or matrix), created on demand.</summary>
    internal static HostSync For([ReadOnlyOperand] object key)
        => key is IHostSyncOwner owner ? owner.GetOrCreateHostSync() : ForArray(key);

    /// <summary>The state of <paramref name="key"/> if one exists; never creates.</summary>
    internal static HostSync? Find([ReadOnlyOperand] object key)
    {
        if (!AnyExists) return null;
        return key is IHostSyncOwner owner ? owner.FindHostSync()
            : s_byKey.TryGetValue(key, out var sync) ? sync : null;
    }

    /// <summary>
    /// Records that the device holds <paramref name="key"/>'s current data: the next host read runs
    /// <paramref name="download"/> (with <paramref name="key"/> as its argument). Replaces a pending older download
    /// and clears a release mark: the key holds a new result.
    /// </summary>
    internal static void Register(object key, Action<object> download)
    {
        var sync = For(key);
        lock (sync._lock)
        {
            sync._pending = download;
            sync._pendingKey = key;
            sync._released = null;
        }
    }

    /// <summary>
    /// Runs <paramref name="key"/>'s pending download, if any; throws the release message when its device data
    /// was freed without a host copy. Returns true when a download ran.
    /// </summary>
    internal static bool TryMaterialize([ReadOnlyOperand] object key)
    {
        var sync = Find(key);
        return sync is not null && sync.MakeHostCurrent();
    }

    /// <summary>
    /// Leaves <paramref name="key"/> with no download pending or running: runs the pending one, and waits for one
    /// another thread is running. For a caller about to free the device buffer the download reads; unlike
    /// <see cref="IsPending"/> followed by <see cref="TryMaterialize"/> it decides under the storage lock, so a
    /// download cannot start between the check and the free. Throws what the download throws (it stays pending).
    /// </summary>
    internal static void Settle(object key)
    {
        var sync = Find(key);
        if (sync is null) return;
        lock (sync._lock)
        {
            if (sync._pending is not null) sync.MakeHostCurrent();
        }
    }

    /// <summary>Downloads the device copy into the host array if it is pending (see <see cref="TryMaterialize"/>).</summary>
    internal bool MakeHostCurrent()
    {
        if (Volatile.Read(ref _pending) is null && !Volatile.Read(ref _downloading)
            && Volatile.Read(ref _released) is null) return false;
        lock (_lock)
        {
            var download = _pending;
            if (download is null)
            {
                // Another thread's download finished while this one waited on the lock, or this is the download's
                // own (re-entrant) read of the array it is filling: either way the host array is the current copy.
                if (!_downloading && _released is { } reason) throw new InvalidOperationException(MessageOf(reason));
                return false;
            }
            var key = _pendingKey!;
            // A host read of an intermediate a probe run quarantined: retain its producer (AutoRetainProbe).
            if (Engines.Autodiff.AutoRetainProbe.Active) Engines.Autodiff.AutoRetainProbe.NoteAccess(key);
            // In this order: IsPending reads both fields without the lock, and must never see "nothing pending, nothing
            // running" while this download is about to read the device buffer (a caller would then free that buffer).
            _downloading = true;
            _pending = null;
            _pendingKey = null;
            Interlocked.Increment(ref s_materializeCount);
            try
            {
                download(key);
            }
            catch
            {
                // Not downloaded (e.g. a host read during CUDA-graph capture, where the stream sync is illegal):
                // the device copy is still the only valid one, so it stays pending.
                _pending = download;
                _pendingKey = key;
                throw;
            }
            finally
            {
                _downloading = false;
            }
            // The download rewrote the array: a form derived from its previous contents is stale.
            if (key is Array written) Engines.Simd.SimdGemm.NoteArrayWritten(written);
            return true;
        }
    }

    /// <summary>True when <paramref name="key"/>'s host data is stale (a device download is pending or running).</summary>
    internal static bool IsPending([ReadOnlyOperand] object key)
    {
        var sync = Find(key);
        // In progress counts as pending: a caller about to free the device buffer then materializes, which waits on
        // the storage lock until the running download has finished reading that buffer.
        return sync is not null && (Volatile.Read(ref sync._pending) is not null || Volatile.Read(ref sync._downloading));
    }

    /// <summary>Drops <paramref name="key"/>'s pending download without running it (its host data was replaced).</summary>
    internal static void Remove(object key)
    {
        var sync = Find(key);
        if (sync is null) return;
        lock (sync._lock)
        {
            sync._pending = null;
            sync._pendingKey = null;
        }
    }

    /// <summary>
    /// Drops <paramref name="key"/>'s pending download because its device data is being freed as dead (no host
    /// copy of a step intermediate); a later host read throws <paramref name="message"/>. Returns true when a
    /// pending download was dropped.
    /// </summary>
    internal static bool Release(object key, string message) => Release(key, (object)message);

    /// <summary>
    /// <see cref="Release(object, string)"/> with a <see cref="ReleaseNote"/>: the message is formatted only if
    /// something reads the key, so a training step's thousands of releases cost no string building.
    /// </summary>
    internal static bool Release(object key, ReleaseNote note) => Release(key, (object)note);

    private static string MessageOf(object reason)
    {
        if (reason is string message) return message;
        var note = (ReleaseNote)reason;
        note.OnRead();
        return note.Describe();
    }

    private static bool Release(object key, object message)
    {
        var sync = For(key);
        lock (sync._lock)
        {
            bool dropped = sync._pending is not null;
            if (dropped) Interlocked.Increment(ref s_releaseCount);
            sync._pending = null;
            sync._pendingKey = null;
            sync._released = message;
            return dropped;
        }
    }

    /// <summary>True when <paramref name="key"/>'s device data was released without a host copy.</summary>
    internal static bool IsReleased(object key) => Find(key) is { } sync && Volatile.Read(ref sync._released) is not null;

    /// <summary>Throws the release message when <paramref name="key"/>'s device data was released.</summary>
    internal static void ThrowIfReleased(object key)
    {
        if (Find(key) is { } sync && Volatile.Read(ref sync._released) is { } reason)
            throw new InvalidOperationException(MessageOf(reason));
    }

    /// <summary>Clears a release mark: the key's host contents were fully rewritten.</summary>
    internal static void ClearReleased(object key)
    {
        if (Find(key) is { } sync) Volatile.Write(ref sync._released, null);
    }

    /// <summary>Exempts <paramref name="key"/> from release of dead step intermediates (kept past its tape).</summary>
    internal static void MarkRetained(object key)
    {
        var sync = For(key);
        Volatile.Write(ref sync._retained, true);
    }

    /// <summary>
    /// <see cref="MarkRetained"/> for a key that already has a state; never creates one. For host-only data, which no
    /// release can reach: an untracked key has nothing to exempt, and creating its state would enter it in the table.
    /// </summary>
    internal static void MarkRetainedIfTracked(object key)
    {
        if (Find(key) is { } sync) Volatile.Write(ref sync._retained, true);
    }

    /// <summary>True when <paramref name="key"/> was exempted from release (see <see cref="MarkRetained"/>).</summary>
    internal static bool IsRetained(object key) => Find(key) is { } sync && Volatile.Read(ref sync._retained);
}
