using System;
using System.IO;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// The param-IO mmap store's <c>aidotnet-paramio-*.bin</c> scratch file must not outlive its process.
/// Before the fix it was only deleted on Dispose/Reset, so a killed process stranded a file that had
/// grown to 68 GB in %TEMP%. Three mechanisms are covered: delete-on-close (closing the handle alone
/// removes the file), Reset deleting it, and the startup sweep reclaiming files earlier processes
/// stranded while leaving one a live process still holds.
///
/// [Collection("WeightRegistry")] serializes against the other tests that Configure/Reset the registry.
/// </summary>
[Collection("WeightRegistry")]
public class ParamIoScratchFileReclaimTests
{
    private static string NewDir()
    {
        var dir = Path.Combine(LocalRoot(), "aidotnet-paramio-sweep-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        Assert.False(MemoryMappedWeightStore.IsNetworkDirectory(dir), $"{dir} must be on a local file system");
        return dir;
    }

    // Reclamation is only tested on local storage: the system temp directory unless it is a network share, else the
    // test output directory.
    private static string LocalRoot() => MemoryMappedWeightStore.IsNetworkDirectory(Path.GetTempPath())
        ? AppContext.BaseDirectory : Path.GetTempPath();

    private static string ScratchName() =>
        MemoryMappedWeightStore.ParamIoFilePrefix + Guid.NewGuid().ToString("N") + MemoryMappedWeightStore.ScratchFileExtension;

    /// <summary>A stranded scratch file, backdated past the sweep's minimum age.</summary>
    private static string GivenOrphan(string dir)
    {
        var path = Path.Combine(dir, ScratchName());
        File.WriteAllBytes(path, new byte[4096]);
        File.SetCreationTimeUtc(path, DateTime.UtcNow - TimeSpan.FromDays(1));
        return path;
    }

    private static void Cleanup(string dir)
    {
        try { Directory.Delete(dir, recursive: true); } catch { /* best-effort */ }
    }

    [Fact]
    public void ClosingOnlyTheHandle_LeavesNoFileOnDisk()
    {
        var dir = NewDir();
        try
        {
            var path = Path.Combine(dir, ScratchName());
            var store = new MemoryMappedWeightStore(path, initialCapacity: 64 * 1024);
            store.Allocate(new byte[1000]);
            Assert.True(File.Exists(path));

            // No explicit delete — only the mapping and the file handle close.
            store.CloseHandlesForTests();

            Assert.False(File.Exists(path), "delete-on-close must remove the scratch file when its handle closes");
            store.Dispose(); // no-op after close
        }
        finally { Cleanup(dir); }
    }

    [Fact]
    public void Reset_DeletesTheParamIoScratchFile()
    {
        try
        {
            var path = WeightRegistry.ParamIoStorePathForTests();
            Assert.True(File.Exists(path));
            Assert.True(MemoryMappedWeightStore.IsScratchFileName(Path.GetFileName(path)));

            WeightRegistry.Reset();

            Assert.False(File.Exists(path), "Reset must delete the param-IO scratch file");
        }
        finally { WeightRegistry.Reset(); }
    }

    [Fact]
    public void Sweep_ReclaimsAStrandedScratchFile()
    {
        var dir = NewDir();
        try
        {
            var orphan = GivenOrphan(dir);

            Assert.Equal(1, MemoryMappedWeightStore.SweepOrphanedFiles(dir));
            Assert.False(File.Exists(orphan));
        }
        finally { Cleanup(dir); }
    }

    [Fact]
    public void Sweep_LeavesAScratchFileHeldOpenByALiveHandle()
    {
        var dir = NewDir();
        try
        {
            var held = GivenOrphan(dir);
            // A live store elsewhere holds its file with a shared (ReadWrite | Delete) handle — the
            // sweep must not delete it even though it is old enough and correctly named.
            using (new FileStream(held, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite | FileShare.Delete))
            {
                Assert.Equal(0, MemoryMappedWeightStore.SweepOrphanedFiles(dir));
                Assert.True(File.Exists(held));
            }

            // Once the holder is gone, the same file is reclaimable.
            Assert.Equal(1, MemoryMappedWeightStore.SweepOrphanedFiles(dir));
            Assert.False(File.Exists(held));
        }
        finally { Cleanup(dir); }
    }

    [Fact]
    public void Sweep_LeavesALiveStoreOfThisProcess_AndFilesThatAreNotOurs()
    {
        var dir = NewDir();
        try
        {
            var livePath = Path.Combine(dir, ScratchName());
            using var store = new MemoryMappedWeightStore(livePath, initialCapacity: 64 * 1024);

            var notOurs = Path.Combine(dir, MemoryMappedWeightStore.ParamIoFilePrefix + "backup.bin");
            File.WriteAllBytes(notOurs, new byte[16]);

            // minimumAge: zero disables the age gate, so only the name and liveness gates protect these.
            Assert.Equal(0, MemoryMappedWeightStore.SweepOrphanedFiles(dir, minimumAge: TimeSpan.Zero));
            Assert.True(File.Exists(livePath));
            Assert.True(File.Exists(notOurs));

            // A correctly named, unheld file younger than the minimum age may belong to a process that
            // is still starting up — the default age gate leaves it.
            var young = Path.Combine(dir, ScratchName());
            File.WriteAllBytes(young, new byte[16]);
            Assert.Equal(0, MemoryMappedWeightStore.SweepOrphanedFiles(dir));
            Assert.True(File.Exists(young));
        }
        finally { Cleanup(dir); }
    }

    [Fact]
    public void NetworkDirectoriesAreNeverSwept()
    {
        // A UNC path is network storage by its form; the guard answers before touching the share.
        string share = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows)
            ? @"\\server\share\temp" : "//server/share/temp";
        Assert.True(MemoryMappedWeightStore.IsNetworkDirectory(share));
        Assert.Equal(0, MemoryMappedWeightStore.SweepOrphanedFiles(share, minimumAge: TimeSpan.Zero));
        Assert.False(MemoryMappedWeightStore.IsNetworkDirectory(NewDirAndCleanup()));
    }

    // TMPDIR=//tmp makes the temp path "//tmp/": on Unix that is the local /tmp, not a share, so it is swept.
    [SkippableFact]
    public void DoubleSlashLocalTempIsNotANetworkDirectory()
    {
        Skip.If(System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows),
            "Windows reads a leading // as UNC.");
        Skip.IfNot(Directory.Exists("/tmp"), "No /tmp on this host.");
        // /tmp itself may be a network mount; the double-slash spelling must classify exactly like the single one.
        Assert.Equal(MemoryMappedWeightStore.IsNetworkDirectory("/tmp/"), MemoryMappedWeightStore.IsNetworkDirectory("//tmp/"));
        Assert.Equal(MemoryMappedWeightStore.IsNetworkDirectory("/tmp/aidotnet-scratch"),
            MemoryMappedWeightStore.IsNetworkDirectory("//tmp/aidotnet-scratch"));
    }

    private static string NewDirAndCleanup()
    {
        var dir = NewDir();
        Cleanup(dir);
        return dir;
    }
}
