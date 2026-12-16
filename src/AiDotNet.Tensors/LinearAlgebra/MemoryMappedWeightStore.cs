using System;
using System.Collections.Generic;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Threading;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Memory-mapped backing store for streamed weights (#1715 redesign). A single growable
/// file is memory-mapped with a writable view; each weight is a 64-byte-aligned
/// <c>(offset, length)</c> slice. The OS page cache provides residency, eviction, AND
/// write-back FOR FREE — so unlike the hand-rolled streaming pool there is no resident-byte
/// accounting, no LRU, no explicit page-out/rehydrate IO, and no write-back-before-drop
/// (the bug class the bespoke pool needed). Under host memory pressure the OS flushes dirty
/// slices to the file and reclaims their pages; the next access faults them back in with the
/// mutations intact. This is exactly the model <c>torch.load(mmap=True)</c> / safetensors use
/// for loading and offloading models that exceed RAM.
/// </summary>
/// <remarks>
/// SPAN LIFETIME CONTRACT: <see cref="GetSpan"/> returns a span aliasing the live mapped
/// region. A grow (triggered only by <see cref="Allocate"/> when capacity is exceeded)
/// re-maps the file and moves the base pointer, invalidating any span obtained earlier. The
/// streaming round-trip registers all weights (Allocate) before reading any back (GetSpan),
/// so a grow never races a held span; callers that interleave must re-fetch the span after an
/// Allocate. All public methods are serialized under an internal lock.
/// </remarks>
internal sealed class MemoryMappedWeightStore : IDisposable
{
    // Slices are 64-byte aligned (cache-line) so adjacent writable aliases never share a cache line;
    // the file capacity is page-aligned (4 KiB) so the OS maps whole pages; the default initial capacity
    // is 64 MiB (sparse — costs no disk until written).
    private const long SliceAlignmentBytes = 64;
    private const long PageAlignmentBytes = 4096;
    private const long DefaultInitialCapacityBytes = 64L * 1024 * 1024;

    private readonly object _lock = new();
    private readonly string _path;
    private FileStream _file;
    private MemoryMappedFile _mmf = null!;
    private MemoryMappedViewAccessor _view = null!;
    private unsafe byte* _base;
    private bool _pointerAcquired;
    private long _capacity;
    private long _used;          // bump-allocation high-water mark
    private bool _disposed;

    /// <summary>Total bytes handed out by <see cref="Allocate"/> (the logical size; the file
    /// capacity may be larger and is sparse where the OS supports it).</summary>
    public long UsedBytes { get { lock (_lock) { return _used; } } }

    /// <summary>Current mapped file capacity in bytes (grows by doubling).</summary>
    public long Capacity { get { lock (_lock) { return _capacity; } } }

    /// <summary>Backing file path — callers that writably-alias a slice (the #1715 param-IO path) open
    /// their own independent MAP_SHARED view of this file at the slice's offset; an alias's mapping
    /// stays valid across a store grow (the file only ever grows, never moves existing bytes).</summary>
    public string Path => _path;

    public MemoryMappedWeightStore(string path, long initialCapacity = DefaultInitialCapacityBytes)
    {
        _path = path ?? throw new ArgumentNullException(nameof(path));
        if (initialCapacity <= 0) throw new ArgumentOutOfRangeException(nameof(initialCapacity));
        _capacity = AlignUp(Math.Max(initialCapacity, PageAlignmentBytes), PageAlignmentBytes);
        // FileShare.ReadWrite so a slice can be writably aliased through an independent MAP_SHARED view
        // (the #1715 param-IO round-trip) concurrently with the store's own mapping. The two mappings
        // touch the same page-cache pages, so writes to disjoint byte ranges stay coherent.
        // FileShare.Delete + FileOptions.DeleteOnClose: the kernel removes the file when the last handle
        // closes — including the handles a killed process loses — so a crashed run no longer strands a
        // multi-GB scratch file (Windows). Aliases open the file by path with ReadWrite | Delete, which
        // Windows requires for any later open of a delete-on-close file. On Unix .NET unlinks the path when
        // this handle closes; the file is NOT unlinked right after open because aliases reopen it by path.
        // A SIGKILL on Unix still strands the file — SweepOrphanedFiles reclaims it on the next run.
        // Clean up the file + handle if any step after CreateNew throws (CreateViewAccessor /
        // AcquirePointer on a recoverable failure) — the ctor never reaches Dispose() on throw, so a
        // partially-created mapping + the backing temp file would otherwise leak.
        try
        {
            _file = new FileStream(_path, FileMode.CreateNew, FileAccess.ReadWrite,
                FileShare.ReadWrite | FileShare.Delete, bufferSize: 4096, FileOptions.DeleteOnClose);
            RegisterLive(_path);
            _file.SetLength(_capacity);
            TryMarkSparse(_file); // unwritten capacity costs no disk where supported (Linux: always; Windows: NTFS)
            Map();
        }
        catch
        {
            try { _file?.Dispose(); } catch (Exception ex) when (IsFileSystemFailure(ex)) { /* best-effort */ }
            try { if (File.Exists(_path)) File.Delete(_path); } catch (Exception ex) when (IsFileSystemFailure(ex)) { /* best-effort */ }
            UnregisterLive(_path);
            throw;
        }
    }

    private unsafe void Map()
    {
        // leaveOpen: true — we own _file and dispose it explicitly; the MMF must not close it
        // so a later Grow can SetLength the same handle. Build into locals and publish only after the
        // pointer is acquired, so a throw from CreateViewAccessor / AcquirePointer disposes the partial
        // MMF/view instead of leaking it (the ctor's catch deletes the file).
        MemoryMappedFile? mmf = null;
        MemoryMappedViewAccessor? view = null;
        bool acquired = false;
        byte* p = null;
        try
        {
            mmf = MemoryMappedFile.CreateFromFile(
                _file, mapName: null, _capacity, MemoryMappedFileAccess.ReadWrite,
                HandleInheritability.None, leaveOpen: true);
            view = mmf.CreateViewAccessor(0, _capacity, MemoryMappedFileAccess.ReadWrite);
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
            acquired = true;
            _mmf = mmf;
            _view = view;
            _base = p;
            _pointerAcquired = true;
        }
        catch
        {
            if (acquired && view is not null) { try { view.SafeMemoryMappedViewHandle.ReleasePointer(); } catch { /* best-effort */ } }
            view?.Dispose();
            mmf?.Dispose();
            throw;
        }
    }

    private unsafe void Unmap()
    {
        if (_pointerAcquired)
        {
            _view.SafeMemoryMappedViewHandle.ReleasePointer();
            _pointerAcquired = false;
        }
        _view?.Flush();           // push dirty pages to the file before tearing the mapping down
        _view?.Dispose();
        _mmf?.Dispose();
        _base = null;
    }

    /// <summary>Bump-allocate a 64-byte-aligned slice, copy <paramref name="data"/> into the
    /// mapped region, and return the byte offset (the handle for <see cref="GetSpan"/>). Grows
    /// the file (doubling) when the current capacity is exceeded.</summary>
    public unsafe long Allocate(ReadOnlySpan<byte> data)
    {
        lock (_lock)
        {
            ThrowIfDisposed();
            long offset = AlignUp(_used, SliceAlignmentBytes);
            long need = offset + data.Length;
            if (need > _capacity) Grow(need);
            data.CopyTo(new Span<byte>(_base + offset, data.Length));
            _used = offset + data.Length;
            return offset;
        }
    }

    /// <summary>Returns a writable span over the slice at <paramref name="offset"/>. Reading
    /// faults the pages in; writing through the span is preserved on the next read and flushed
    /// to disk under memory pressure (MAP_SHARED semantics). See the span-lifetime contract.</summary>
    public unsafe Span<byte> GetSpan(long offset, int length)
    {
        lock (_lock)
        {
            ThrowIfDisposed();
            // Validate offset first, then length against the remaining span — `offset + length` could
            // overflow before the comparison and then `_base + offset` would form a span from a bad address.
            if (offset < 0 || length < 0 || offset > _used || length > _used - offset)
            {
                long end = offset >= 0 && length >= 0 && offset <= long.MaxValue - length
                    ? offset + length
                    : long.MaxValue;
                throw new ArgumentOutOfRangeException(nameof(offset),
                    $"slice [{offset},{end}) is outside the allocated region [0,{_used}).");
            }
            return new Span<byte>(_base + offset, length);
        }
    }

    private unsafe void Grow(long minCapacity)
    {
        long newCap = _capacity;
        while (newCap < minCapacity) newCap = checked(newCap * 2);
        newCap = AlignUp(newCap, PageAlignmentBytes);

        // Tear the mapping down (flushing dirty pages to the file), grow the file, re-map. The
        // file bytes already written persist across SetLength, so offsets stay valid.
        Unmap();
        _file.SetLength(newCap);
        _capacity = newCap;
        Map();
    }

    private static long AlignUp(long value, long alignment) => (value + (alignment - 1)) & ~(alignment - 1);

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(MemoryMappedWeightStore));
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed) return;
            CloseHandles();
            // Delete-on-close already removed the file when the handle closed; this explicit delete is the
            // backstop for a file system that ignores the flag. Either way the file is gone after Dispose
            // (on Windows a still-live writable alias keeps it delete-pending until that alias closes).
            try { if (File.Exists(_path)) File.Delete(_path); } catch (Exception ex) when (IsFileSystemFailure(ex)) { /* best-effort */ }
            UnregisterLive(_path);
        }
    }

    /// <summary>
    /// Closes the mapping and the file handle and NOTHING else — no explicit delete. Exists so tests can
    /// observe delete-on-close for what it is: <see cref="Dispose"/> also deletes the file, so "the file is
    /// gone after Dispose" would keep passing if <see cref="FileOptions.DeleteOnClose"/> were dropped.
    /// The store is unusable afterwards (same as after Dispose).
    /// </summary>
    internal void CloseHandlesForTests()
    {
        lock (_lock)
        {
            if (_disposed) return;
            CloseHandles();
            UnregisterLive(_path);
        }
    }

    private void CloseHandles()
    {
        _disposed = true;
        try { Unmap(); } catch (Exception ex) when (IsFileSystemFailure(ex)) { /* best-effort teardown */ }
        try { _file?.Dispose(); } catch (Exception ex) when (IsFileSystemFailure(ex)) { /* best-effort */ }
    }

    // ---- orphan sweep ---------------------------------------------------------------------------

    /// <summary>File-name prefix of the param-IO scratch files <c>WeightRegistry</c> mints:
    /// prefix + 32-digit "N" Guid + <see cref="ScratchFileExtension"/>.</summary>
    internal const string ParamIoFilePrefix = "aidotnet-paramio-";
    internal const string ScratchFileExtension = ".bin";

    /// <summary>A scratch file must be at least this old before another process's sweep may delete it —
    /// the same backstop <see cref="StreamingTensorPool.OrphanMinimumAge"/> uses for pool directories.</summary>
    internal static TimeSpan OrphanMinimumAge => StreamingTensorPool.OrphanMinimumAge;

    private static readonly object SweepState = new();
    private static readonly StringComparer PathComparer =
        RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal;
    private static readonly HashSet<string> _liveFiles = new(PathComparer);
    private static readonly HashSet<string> _sweptDirs = new(PathComparer);

    private static string NormalizePath(string path)
    {
        try { return System.IO.Path.GetFullPath(path).TrimEnd(System.IO.Path.DirectorySeparatorChar, System.IO.Path.AltDirectorySeparatorChar); }
        catch (Exception ex) when (IsFileSystemFailure(ex)) { return path; }
    }

    private static void RegisterLive(string path) { lock (SweepState) _liveFiles.Add(NormalizePath(path)); }
    private static void UnregisterLive(string path) { lock (SweepState) _liveFiles.Remove(NormalizePath(path)); }
    private static bool IsLive(string path) { lock (SweepState) return _liveFiles.Contains(NormalizePath(path)); }

    /// <summary>
    /// Once per directory per process, reclaims orphaned param-IO scratch files on a background thread
    /// (never delays store creation or process exit). Honours the same opt-out as the streaming pool's
    /// sweep (<c>TensorMemoryOptions.StreamingPoolSweep</c> / <c>AIDOTNET_STREAMING_POOL_NO_SWEEP</c>).
    /// </summary>
    internal static void ScheduleOrphanSweep(string directory)
    {
        if (!AiDotNet.Tensors.Helpers.TensorMemoryOptions.StreamingPoolSweep) return;
        lock (SweepState)
        {
            if (!_sweptDirs.Add(NormalizePath(directory))) return;
        }
        var thread = new Thread(() =>
        {
            try { SweepOrphanedFiles(directory); }
            catch (Exception ex) when (IsFileSystemFailure(ex)) { /* best-effort: the next process sweeps again */ }
        })
        {
            IsBackground = true,
            Name = "aidotnet-paramio-sweep",
        };
        AiDotNet.Tensors.Helpers.DetachedContext.Start(thread);
    }

    /// <summary>
    /// Deletes param-IO scratch files stranded by processes that died before <see cref="Dispose"/>.
    /// Mirrors <c>StreamingTensorPool.SweepOrphanedBackingStores</c>: a file must clear four gates —
    /// (1) its name is one we mint (prefix + 32 hex digits + .bin), (2) it is not a live store of THIS
    /// process, (3) it is older than <paramref name="minimumAge"/>, (4) it opens exclusively (a live
    /// store in another process holds a shared handle — on Unix a shared flock — so the probe fails).
    /// Every failure is swallowed; leaving a file is always safe.
    /// </summary>
    /// <returns>Number of files reclaimed.</returns>
    internal static int SweepOrphanedFiles(string directory, TimeSpan? minimumAge = null)
    {
        int reclaimed = 0;
        DateTime cutoff = DateTime.UtcNow - (minimumAge ?? OrphanMinimumAge);
        // On a network file system the exclusive-open probe does not prove the owner is gone (Unix .NET takes no
        // advisory lock on writable NFS handles, and another host's process is invisible), so nothing is reclaimed.
        if (IsNetworkDirectory(directory)) return 0;

        string[] candidates;
        try { candidates = Directory.GetFiles(directory, ParamIoFilePrefix + "*" + ScratchFileExtension); }
        catch (Exception ex) when (IsFileSystemFailure(ex)) { return 0; }

        foreach (string file in candidates)
        {
            try
            {
                if (!IsScratchFileName(System.IO.Path.GetFileName(file))) continue;
                if (IsLive(file)) continue;
                if (File.GetCreationTimeUtc(file) > cutoff) continue;
                if (!CanOpenExclusively(file)) continue;
                File.Delete(file);
                reclaimed++;
            }
            catch (Exception ex) when (IsFileSystemFailure(ex))
            {
                // Raced with its owner, permissions, or a handle we cannot see — the next process sweeps again.
            }
        }
        return reclaimed;
    }

    /// <summary>
    /// The directory is, or may be, on a network file system: a UNC path, or a path whose symlink-resolved location
    /// lies on a drive or mount the OS reports as network. When the location cannot be established the answer is
    /// true, so the sweep reclaims nothing rather than guess.
    /// </summary>
    internal static bool IsNetworkDirectory(string directory)
    {
        try
        {
            // Check the path as given first: on Unix GetFullPath collapses a leading "//server/share" to "/server/share".
            // Only a spelling naming a server AND a share counts: "//tmp" (TMPDIR=//tmp) is a local directory.
            if (IsUncShare(directory)) return true;
            string full = ResolvePhysicalPath(System.IO.Path.GetFullPath(directory));
            if (IsUncShare(full)) return true;
            var comparison = RuntimeInformationIsWindows ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
            DriveInfo? best = null;
            int bestLength = -1;
            foreach (var drive in DriveInfo.GetDrives())
            {
                string root = drive.RootDirectory.FullName;
                if (root.Length <= bestLength || !IsUnderRoot(full, root, comparison)) continue;
                best = drive;
                bestLength = root.Length;
            }
            return best is null || best.DriveType == DriveType.Network;
        }
        catch (Exception ex) when (IsFileSystemFailure(ex))
        {
            return true;
        }
    }

    // "//server/share[/...]" or "\\server\share[\...]": two leading separators, then a server and a share segment.
    private static bool IsUncShare(string path)
    {
        if (!IsUncPath(path)) return false;
        var segments = path.Substring(2).Split(new[] { '/', '\\' }, StringSplitOptions.RemoveEmptyEntries);
        if (segments.Length < 2) return false;
        // Unix has no UNC: the kernel reads "//tmp/x" as "/tmp/x". When that first segment is a local directory the
        // path is local (its mount is then classified by the drive check); otherwise it is kept as a possible share.
        return RuntimeInformationIsWindows || !Directory.Exists("/" + segments[0]);
    }

    private static bool IsUncPath(string path) =>
        path.StartsWith(@"\\", StringComparison.Ordinal) || path.StartsWith("//", StringComparison.Ordinal);

    // The mount root contains the path only at a separator boundary: /mnt/nfs-old does not contain /mnt/nfs-oldSibling.
    private static bool IsUnderRoot(string path, string root, StringComparison comparison)
    {
        if (!path.StartsWith(root, comparison)) return false;
        if (path.Length == root.Length) return true;
        char last = root[root.Length - 1];
        if (last == System.IO.Path.DirectorySeparatorChar || last == System.IO.Path.AltDirectorySeparatorChar) return true;
        char next = path[root.Length];
        return next == System.IO.Path.DirectorySeparatorChar || next == System.IO.Path.AltDirectorySeparatorChar;
    }

    // Follows symbolic links and junctions in every existing component, so a link into a network mount is classified
    // by where it leads; components that do not exist yet are kept as written.
    private static string ResolvePhysicalPath(string full)
    {
#if NET6_0_OR_GREATER
        string root = System.IO.Path.GetPathRoot(full) ?? string.Empty;
        string current = root;
        var parts = full.Substring(root.Length).Split(new[] { System.IO.Path.DirectorySeparatorChar, System.IO.Path.AltDirectorySeparatorChar },
            StringSplitOptions.RemoveEmptyEntries);
        for (int i = 0; i < parts.Length; i++)
        {
            string next = Join(current, parts[i]);
            if (!Directory.Exists(next))
            {
                for (int rest = i + 1; rest < parts.Length; rest++) next = Join(next, parts[rest]);
                return next;
            }
            var info = new DirectoryInfo(next);
            current = info.LinkTarget is null ? next : (info.ResolveLinkTarget(returnFinalTarget: true)?.FullName ?? next);
        }
        return current;

        // The parts come from splitting the path at separators, so none is rooted: a plain join cannot drop current.
        static string Join(string head, string part)
        {
            char last = head.Length > 0 ? head[head.Length - 1] : System.IO.Path.DirectorySeparatorChar;
            bool separated = last == System.IO.Path.DirectorySeparatorChar || last == System.IO.Path.AltDirectorySeparatorChar;
            return separated ? head + part : head + System.IO.Path.DirectorySeparatorChar + part;
        }
#else
        return full;
#endif
    }

    // The failures a best-effort file-system step tolerates; anything else (a bug) propagates.
    private static bool IsFileSystemFailure(Exception ex) => ex is IOException or UnauthorizedAccessException
        or ArgumentException or NotSupportedException or System.Security.SecurityException or ObjectDisposedException;

    private static bool RuntimeInformationIsWindows =>
        System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows);

    /// <summary>True for exactly <see cref="ParamIoFilePrefix"/> + 32 hex digits + <see cref="ScratchFileExtension"/>
    /// — a prefix match alone (e.g. a user's <c>aidotnet-paramio-backup.bin</c>) is not ownership.</summary>
    internal static bool IsScratchFileName(string? name)
    {
        int expected = ParamIoFilePrefix.Length + 32 + ScratchFileExtension.Length;
        if (name is null || name.Length != expected) return false;
        if (!name.StartsWith(ParamIoFilePrefix, StringComparison.Ordinal)) return false;
        if (!name.EndsWith(ScratchFileExtension, StringComparison.OrdinalIgnoreCase)) return false;
        for (int i = ParamIoFilePrefix.Length; i < ParamIoFilePrefix.Length + 32; i++)
        {
            if (!Uri.IsHexDigit(name[i])) return false;
        }
        return true;
    }

    /// <summary>Opening for read with <see cref="FileShare.None"/> is refused while any other handle is
    /// open (Windows share modes; Unix: .NET takes an exclusive flock that a live shared lock blocks).</summary>
    private static bool CanOpenExclusively(string path)
    {
        try
        {
            using var probe = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None);
            return true;
        }
        catch (IOException) { return false; }
        catch (UnauthorizedAccessException) { return false; }
    }

    /// <summary>Best-effort sparse-file marking so unwritten capacity costs no disk. Linux/macOS
    /// make truncated files sparse automatically; on Windows (NTFS) we must request it via
    /// FSCTL_SET_SPARSE. Failure is non-fatal — the file is simply fully allocated.</summary>
    private static void TryMarkSparse(FileStream file)
    {
        if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows)) return; // POSIX truncate is already sparse
        try
        {
            const uint FSCTL_SET_SPARSE = 0x000900C4;
            DeviceIoControl(file.SafeFileHandle.DangerousGetHandle(), FSCTL_SET_SPARSE,
                IntPtr.Zero, 0, IntPtr.Zero, 0, out _, IntPtr.Zero);
        }
        catch { /* sparse is an optimization, not a correctness requirement */ }
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool DeviceIoControl(
        IntPtr hDevice, uint dwIoControlCode, IntPtr lpInBuffer, uint nInBufferSize,
        IntPtr lpOutBuffer, uint nOutBufferSize, out uint lpBytesReturned, IntPtr lpOverlapped);
}
