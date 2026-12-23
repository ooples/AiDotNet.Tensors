using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers.Autotune;
using Xunit;

namespace AiDotNet.Tensors.Tests.Helpers.Autotune;

/// <summary>
/// The cache must round-trip entries whose canonical key is long (typed-evolution identities: a 64-hex stable key and
/// a ten-dimension shape) under ordinary and deep roots on every runtime. On .NET Framework the full-stem file name
/// pushed such paths past MAX_PATH, the atomic rename threw, TryStore returned false and every lookup missed.
/// </summary>
[Collection("AutotuneCacheTests")]
public sealed class AutotuneCacheLongPathTests : IDisposable
{
    private const string EnvVar = "AIDOTNET_AUTOTUNE_CACHE_PATH";
    private readonly string _tempRoot;
    private readonly string? _originalEnv;

    public AutotuneCacheLongPathTests()
    {
        _originalEnv = Environment.GetEnvironmentVariable(EnvVar);
        _tempRoot = Path.Combine(Path.GetTempPath(), "aidotnet-autotune-longpath-" + Guid.NewGuid().ToString("N"));
    }

    public void Dispose()
    {
        Environment.SetEnvironmentVariable(EnvVar, _originalEnv);
        try
        {
            // The deep root's children exceed MAX_PATH; delete through an extended-length path on Windows.
            string root = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? @"\\?\" + Path.GetFullPath(_tempRoot) : _tempRoot;
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
        catch
        {
            // Best-effort cleanup.
        }
    }

    // The shape of the einsum typed-evolution entry that failed on net471.
    private static readonly KernelId LongKernel =
        new("einsum-evolution", "typed-evolution-7a7b6d9b0fb4cdc606d157a9d1ab0f598f3774fa6f255c3d16ee51bf75b9cc34");
    private static readonly ShapeProfile LongShape = new(3, 2, 32, 8, 2, 8, 16, 2, 16, 64);

    private static KernelChoice Choice(string variant) => new()
    {
        Variant = variant,
        Parameters = new Dictionary<string, string> { ["tile"] = "64" },
        MeasuredGflops = 12.5,
        MeasuredTimeMs = 0.25,
    };

    private void UseRoot(string root) => Environment.SetEnvironmentVariable(EnvVar, root);

    [Fact]
    public void Lookup_InvalidCacheRoot_IsACacheMiss()
    {
        UseRoot(Path.Combine(_tempRoot, "cache") + "|invalid");
        Assert.Null(AutotuneCache.Lookup(LongKernel, LongShape));
    }

    [Fact]
    public void LongKey_UnderTempRoot_RoundTrips()
    {
        // _tempRoot + fingerprint + the full-stem name is ~262 characters: the exact net471 failure.
        UseRoot(_tempRoot);
        Assert.True(AutotuneCache.TryStore(LongKernel, LongShape, Choice("long")));
        KernelChoice? loaded = AutotuneCache.Lookup(LongKernel, LongShape);
        Assert.NotNull(loaded);
        Assert.Equal("long", loaded!.Variant);
        Assert.Equal("64", loaded.Parameters["tile"]);
    }

    [Fact]
    public void LongKey_UnderDeepRoot_RoundTrips()
    {
        // Even the bounded file name exceeds MAX_PATH here; .NET Framework must use an extended-length path.
        string deep = Path.Combine(_tempRoot, new string('d', 80), new string('e', 80), new string('f', 80));
        UseRoot(deep);
        Assert.True(AutotuneCache.TryStore(LongKernel, LongShape, Choice("deep")));
        Assert.Equal("deep", AutotuneCache.Lookup(LongKernel, LongShape)?.Variant);

        var shortKernel = new KernelId("gemm", "short");
        var shortShape = new ShapeProfile(4, 4);
        Assert.True(AutotuneCache.TryStore(shortKernel, shortShape, Choice("short")));
        Assert.Equal("short", AutotuneCache.Lookup(shortKernel, shortShape)?.Variant);
    }

    [Fact]
    public void ClearCurrentHardware_UnderDeepRoot_RemovesTheEntries()
    {
        // The entries sit at extended-length paths here; the clear must reach them or a forced re-tune is ignored.
        string deep = Path.Combine(_tempRoot, new string('d', 80), new string('e', 80), new string('f', 80));
        UseRoot(deep);
        var shortKernel = new KernelId("gemm", "short");
        var shortShape = new ShapeProfile(4, 4);
        Assert.True(AutotuneCache.TryStore(LongKernel, LongShape, Choice("deep")));
        Assert.True(AutotuneCache.TryStore(shortKernel, shortShape, Choice("short")));
        Assert.Equal("deep", AutotuneCache.Lookup(LongKernel, LongShape)?.Variant);

        AutotuneCache.ClearCurrentHardware();

        Assert.Null(AutotuneCache.Lookup(LongKernel, LongShape));
        Assert.Null(AutotuneCache.Lookup(shortKernel, shortShape));
    }

    [Theory]
    [InlineData("C:")]
    [InlineData(@"C:\")]
    [InlineData("cache")]
    [InlineData("cache/")]
    [InlineData(@"cache\")]
    [InlineData("/var/cache")]
    public void CacheSubPath_KeepsPathCombineSemanticsForTheRoot(string root)
    {
        // Follow this runtime's Path.Combine rules, including for a bare drive ("C:").
        Assert.Equal(Path.Combine(root, "fp", "entry.json"), AutotuneCache.CacheSubPath(root, "fp", "entry.json"));
    }

    [Fact]
    public void CacheSubPath_RefusesARootedOrEmptySegment()
    {
        string rooted = Path.Combine(Path.GetTempPath(), "elsewhere");
        Assert.Throws<ArgumentException>(() => AutotuneCache.CacheSubPath(_tempRoot, rooted));
        Assert.Throws<ArgumentException>(() => AutotuneCache.CacheSubPath(_tempRoot, "fp", ""));
    }

    [Fact]
    public void LongKey_FileNameIsBounded_AndShortKeysKeepTheirName()
    {
        string longKey = AutotuneCache.CacheKey(LongKernel, LongShape);
        Assert.True(longKey.Length > AutotuneCache.MaxDirectKeyLength);
        string longName = AutotuneCache.FileNameFor(longKey);
        Assert.True(longName.Length <= 80, longName);
        Assert.StartsWith(longKey.Substring(0, 40), longName, StringComparison.Ordinal);

        string shortKey = AutotuneCache.CacheKey(new KernelId("gemm", "short"), new ShapeProfile(4, 4));
        Assert.Equal(shortKey + ".json", AutotuneCache.FileNameFor(shortKey));

        // Distinct long keys sharing the readable prefix get distinct names.
        string otherKey = AutotuneCache.CacheKey(LongKernel, new ShapeProfile(3, 2, 32, 8, 2, 8, 16, 2, 16, 65));
        Assert.NotEqual(longName, AutotuneCache.FileNameFor(otherKey));
    }

    [Fact]
    public void HashedEntry_WhoseStoredKeyDiffers_IsAMiss()
    {
        UseRoot(_tempRoot);
        Assert.True(AutotuneCache.TryStore(LongKernel, LongShape, Choice("mine")));
        string dir = Path.Combine(_tempRoot, AutotuneCache.CurrentHardwareFingerprint);
        string file = Assert.Single(Directory.GetFiles(dir, "*.json"));
        string json = File.ReadAllText(file);
        string key = AutotuneCache.CacheKey(LongKernel, LongShape);
        Assert.Contains(key, json);
        File.WriteAllText(file, json.Replace(key, key + "-someone-else"));
        File.SetLastWriteTimeUtc(file, DateTime.UtcNow.AddMinutes(1));   // defeat the stat memo
        Assert.Null(AutotuneCache.Lookup(LongKernel, LongShape));
    }

    [SkippableFact]
    public void ExtendedLength_PrefixesOnlyPathsPastMaxPath_OnWindows()
    {
        Skip.IfNot(RuntimeInformation.IsOSPlatform(OSPlatform.Windows), "MAX_PATH is a Windows limit.");
        string shortPath = Path.Combine(Path.GetTempPath(), "a.json");
        Assert.Equal(shortPath, AutotuneCache.ExtendedLengthIfNeeded(shortPath, legacyPathLimits: true));

        string longPath = Path.Combine(Path.GetTempPath(), new string('p', 120), new string('q', 120), "a.json");
        Assert.Equal(@"\\?\" + Path.GetFullPath(longPath), AutotuneCache.ExtendedLengthIfNeeded(longPath, legacyPathLimits: true));
        Assert.Equal(longPath, AutotuneCache.ExtendedLengthIfNeeded(longPath, legacyPathLimits: false));
        Assert.Equal(@"\\?\UNC\server\share\" + new string('r', 250) + @"\a.json",
            AutotuneCache.ExtendedLengthIfNeeded(@"\\server\share\" + new string('r', 250) + @"\a.json", legacyPathLimits: true));
    }
}
