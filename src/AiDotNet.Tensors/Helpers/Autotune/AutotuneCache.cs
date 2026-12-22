using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace AiDotNet.Tensors.Helpers.Autotune;

/// <summary>
/// Persistent on-disk cache of auto-tuner winners, keyed by hardware fingerprint,
/// kernel id, and input shape. Lets benchmark choices survive across process
/// restarts — first run pays the tuning cost, every subsequent run on the same
/// machine loads the winner directly.
///
/// <para><b>Location:</b> <c>~/.aidotnet/autotune/{fingerprint}/{kernelStem}__{shape}.json</c>.
/// Override the root via environment variable <c>AIDOTNET_AUTOTUNE_CACHE_PATH</c>
/// (useful for CI, benchmarks, or multi-tenant hosts). Hardware fingerprint is
/// computed by <see cref="HardwareFingerprint"/> — a CPU moved between machines
/// keeps older entries isolated by living in its own directory.</para>
///
/// <para><b>Concurrency:</b> writes are atomic (write-to-tmp + rename). Readers
/// never observe a half-written file. Concurrent writers for the same key pick
/// last-write-wins; since benchmarked winners are expected to be stable on the
/// same shape/hardware, this races-to-the-same-value.</para>
///
/// <para><b>Corruption handling:</b> malformed or truncated files on read are
/// treated as a cache miss (<see cref="Lookup"/> returns null) and never throw.
/// Callers should re-run the benchmark and <see cref="Store"/> a fresh winner.</para>
///
/// <para><b>Differentiator:</b> PyTorch's <c>max_autotune</c> is per-session and
/// opt-in — every <c>torch.compile</c> call re-benchmarks from scratch. With
/// <see cref="AutotuneCache"/> the second run feels "instant" because the
/// expensive search has already happened.</para>
/// </summary>
public static class AutotuneCache
{
    private const string EnvVarCachePath = "AIDOTNET_AUTOTUNE_CACHE_PATH";

    internal static readonly AiDotNet.Tensors.Engines.LegacyEnvironmentOption<string?> CachePathOption =
        AiDotNet.Tensors.Engines.LegacyEnvironmentParse.Path(EnvVarCachePath, "AutotuneCache.CachePath", readEveryTime: true);

    /// <summary>
    /// The autotune cache root, or null for <c>~/.aidotnet/autotune/</c>. Replaces the deprecated
    /// <c>AIDOTNET_AUTOTUNE_CACHE_PATH</c>.
    /// </summary>
    public static string? CachePath { get => CachePathOption.Value; set => CachePathOption.Set(value); }

    /// <summary>
    /// The schema version this binary can read. Must match
    /// <see cref="KernelChoice.SchemaVersion"/>'s default. Files with a higher
    /// version are treated as misses (forward-compat escape hatch for newer
    /// library versions that extend the schema); files with a non-positive
    /// version are treated as corruption.
    /// </summary>
    internal const int CurrentSchemaVersion = 1;

    private static readonly JsonSerializerOptions _jsonOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
    };

    private static readonly object _lock = new();

    // Process-wide in-memory memo of the (resolved-path -> parsed choice) lookup result, keyed by
    // path and VALIDATED against the file's last-write time. Re-reading + JSON-parsing the autotune
    // JSON from disk on every GEMM call was pure per-call overhead — File.ReadAllText +
    // JsonSerializer.Deserialize dominated the compiled-replay hot path (measured ~33% of runtime).
    // A cache hit now costs a single FileInfo stat (the same File.Exists stat the old code already
    // did) instead of a full read+parse. Validating against LastWriteTimeUtc keeps the memo honest
    // when the file changes out-of-band (Store rewrites it, ClearCurrentHardware deletes it, or a
    // sibling process updates it), so correctness matches a fresh disk read while the hot path skips
    // the read+parse. Concurrent-safe; a first-access race just repeats the idempotent disk read.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, (DateTime WriteUtc, KernelChoice? Choice)> _memo
        = new(System.StringComparer.Ordinal);

    private static readonly string _defaultHomeCachePath = ComputeDefaultHomeCachePath();

    private static string ComputeDefaultHomeCachePath()
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (string.IsNullOrWhiteSpace(home))
            home = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        return Path.Combine(home, ".aidotnet", "autotune");
    }

    /// <summary>
    /// Default cache root. Resolves to <c>~/.aidotnet/autotune/</c> unless <see cref="CachePath"/> (or the deprecated
    /// <c>AIDOTNET_AUTOTUNE_CACHE_PATH</c>) is set, in which case that value is used verbatim as the root.
    /// </summary>
    public static string DefaultCachePath
    {
        get
        {
            string? overridePath = CachePathOption.Value;
            if (overridePath is not null && !string.IsNullOrWhiteSpace(overridePath)) return overridePath;
            return _defaultHomeCachePath;
        }
    }

    /// <summary>
    /// Short, filesystem-safe string uniquely identifying the current CPU.
    /// Exposed for diagnostic logging and for consumers that want to display
    /// "tuned for &lt;fingerprint&gt;" in their UI.
    /// </summary>
    public static string CurrentHardwareFingerprint => HardwareFingerprint.Current;

    /// <summary>
    /// Looks up a previously-recorded winner for the given kernel + shape on the
    /// current hardware. Returns null on a cache miss — or on any form of
    /// corruption (missing file, malformed JSON, truncation, schema mismatch).
    /// Never throws.
    /// </summary>
    public static KernelChoice? Lookup(KernelId kernelId, ShapeProfile shape)
    {
        // Stat-validated memo (see _memo): one FileInfo stat replaces the per-call read+parse on a
        // cache hit, while re-reading whenever the on-disk file changes (or disappears).
        string key = CacheKey(kernelId, shape);
        string path = ResolvePath(key);
        try
        {
            var fi = new FileInfo(path);
            if (!fi.Exists)
            {
                _memo.TryRemove(path, out _);
                // A long key used to be stored under its full stem; runtimes without a path-length limit may still
                // hold that entry, so read it (verified against the key) instead of forcing a re-tune.
                return IsHashedFileName(path) ? LookupFromDisk(LegacyPath(key), key) : null;
            }
            DateTime writeUtc = fi.LastWriteTimeUtc;   // reuses the stat FileInfo.Exists already did
            if (_memo.TryGetValue(path, out var e) && e.WriteUtc == writeUtc)
                return e.Choice;                        // hit: skip the read + JSON parse

            KernelChoice? result = LookupFromDisk(path, key);
            _memo[path] = (writeUtc, result);
            return result;
        }
        catch
        {
            // Stat failure (permissions, race) — fall back to a direct disk read, don't memoize.
            return LookupFromDisk(path, key);
        }
    }

    private static KernelChoice? LookupFromDisk(string path, string key)
    {
        try
        {
            if (!File.Exists(path)) return null;

            string json = File.ReadAllText(path);
            if (string.IsNullOrWhiteSpace(json)) return null;

            // The file must belong to this key. A hashed file name carries only a digest, so its entry is accepted
            // only when the full key stored inside matches; a full-stem file written before keys were stored has
            // none, and its name is already the key.
            if (!StoredKeyMatches(json, key, required: IsHashedFileName(path))) return null;

            var choice = JsonSerializer.Deserialize<KernelChoice>(json, _jsonOptions);
            if (choice is null) return null;

            // Schema-version gate: reject files newer than we know how to read
            // (forward-incompatible) and files with SchemaVersion <= 0 (written
            // by a broken writer).
            if (choice.SchemaVersion <= 0 || choice.SchemaVersion > CurrentSchemaVersion) return null;

            // Payload-completeness gate: KernelChoice's `Variant` and `Parameters`
            // are non-nullable in the C# type, but System.Text.Json will happily
            // assign null if the JSON explicitly contains `"Variant": null` (the
            // property initializer only runs when the key is absent). A partial
            // or tampered file like `{"Variant":null,"Parameters":null,"SchemaVersion":1}`
            // deserializes without throwing. Callers of Lookup then dereference
            // those fields and crash — so we promote incomplete payloads to a
            // safe cache miss here, and the caller re-runs the benchmark.
            if (string.IsNullOrWhiteSpace(choice.Variant)) return null;
            if (choice.Parameters is null) return null;

            // Per-entry null gate: Dictionary<string,string> in C# declares
            // non-nullable values, but System.Text.Json will happily deserialize
            // `{"Parameters":{"TileM":null}}` into a dictionary whose "TileM"
            // entry has a null value. A consumer that does
            // `int.Parse(choice.Parameters["TileM"])` then NREs. Treat any null
            // value as corruption and return a miss rather than leaking nulls
            // to the caller. Empty-string values are intentionally allowed —
            // some kernel categories may legitimately store empty metadata.
            foreach (var kv in choice.Parameters)
            {
                if (kv.Value is null) return null;
            }

            return choice;
        }
        catch
        {
            // Disk I/O errors, JSON parse failures, permission errors — all
            // become cache misses. The caller's fallback is to re-run the
            // benchmark, so a miss is always safe.
            return null;
        }
    }

    /// <summary>
    /// Records a winning configuration to disk. Write is atomic — readers never
    /// observe a partial file. Concurrent writers race to last-write-wins, which
    /// is safe because the winner for the same shape on the same hardware is
    /// expected to be deterministic.
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="winner"/> is null.</exception>
    /// <exception cref="ArgumentException">The winner has a missing
    /// <see cref="KernelChoice.Variant"/> or null
    /// <see cref="KernelChoice.Parameters"/> — failing loudly here keeps the
    /// <c>Store</c> → <c>Lookup</c> round-trip contract honest, instead of
    /// writing a file that the reader would immediately reject as corruption.</exception>
    /// <exception cref="IOException">Thrown only for non-recoverable filesystem
    /// failures (disk full, read-only cache root). Callers who consider the
    /// cache optional should wrap in a try/catch.</exception>
    public static void Store(KernelId kernelId, ShapeProfile shape, KernelChoice winner)
    {
        if (winner is null) throw new ArgumentNullException(nameof(winner));

        // Boundary validation: reject the same "incomplete payload" shapes that
        // Lookup's completeness guard refuses to return. Without this, a caller
        // could store `new KernelChoice { Variant = null, Parameters = null }`,
        // succeed, and then see Lookup() report a miss — silently breaking the
        // round-trip contract. Fail loudly at the write boundary instead.
        if (string.IsNullOrWhiteSpace(winner.Variant))
            throw new ArgumentException(
                "KernelChoice.Variant must be a non-empty, non-whitespace string. " +
                "A winner without a variant identifier is not a valid cache entry.",
                nameof(winner));
        if (winner.Parameters is null)
            throw new ArgumentException(
                "KernelChoice.Parameters must not be null (use an empty dictionary " +
                "if no tuned hyperparameters apply).",
                nameof(winner));
        // Per-entry null gate: mirrors Lookup's completeness check. Writing a
        // null value to disk would succeed (Text.Json happily serializes null
        // in a Dictionary<string,string>), then Lookup's per-entry guard
        // would reject it — the Store → Lookup round-trip would silently
        // break. Fail at the boundary instead. Empty strings are allowed
        // because some kernel categories may legitimately use them.
        foreach (var kv in winner.Parameters)
        {
            if (kv.Value is null)
                throw new ArgumentException(
                    $"KernelChoice.Parameters['{kv.Key}'] is null. All tuned " +
                    "parameter values must be non-null strings (empty is allowed).",
                    nameof(winner));
        }

        // Persist a shallow copy rather than the caller's instance so we can:
        //   (1) stamp CurrentSchemaVersion authoritatively — callers don't get
        //       to write arbitrary SchemaVersion values that Lookup would then
        //       reject (same round-trip contract as above).
        //   (2) defensively copy Parameters so a later mutation by the caller
        //       doesn't alter what ends up on disk (or doesn't, if we lose a
        //       race with the write).
        //   (3) leave the caller's object untouched — no surprising side effects.
        var persisted = new KernelChoice
        {
            Variant        = winner.Variant,
            Parameters     = new Dictionary<string, string>(winner.Parameters),
            MeasuredGflops = winner.MeasuredGflops,
            MeasuredTimeMs = winner.MeasuredTimeMs,
            RecordedAtUtc  = winner.RecordedAtUtc,
            SchemaVersion  = CurrentSchemaVersion,
        };

        // Serialize outside the lock so we don't hold it across JSON work.
        string key = CacheKey(kernelId, shape);
        string json = WithStoredKey(JsonSerializer.Serialize(persisted, _jsonOptions), key);

        string finalPath = ResolvePath(key);
        string directory = Path.GetDirectoryName(finalPath)
            ?? throw new InvalidOperationException($"Cannot resolve directory from path '{finalPath}'");
        Directory.CreateDirectory(directory);

        // Atomic write: write to a sibling .tmp file, then rename over the target.
        // Rename is atomic at the filesystem level on NTFS and ext4 when both
        // paths share a filesystem (they do, same directory), so concurrent
        // readers see either the old file or the new file — never a half-written
        // one.
        // Do not append to the already-long canonical winner filename: on .NET Framework a valid
        // final path can otherwise become an unusable temporary path. Keep the unique temp on the same volume.
        string tmpPath = Path.Combine(directory, ".autotune-" + Guid.NewGuid().ToString("N") + ".tmp");
        try
        {
            File.WriteAllText(tmpPath, json);

            // Move with overwrite. File.Move's 'overwrite' overload is net5+;
            // emulate atomicity on older runtimes via File.Replace when possible,
            // otherwise fall back to delete+move (briefly non-atomic, but this
            // path runs only on net471).
#if NET5_0_OR_GREATER
            File.Move(tmpPath, finalPath, overwrite: true);
#else
            if (File.Exists(finalPath))
            {
                try
                {
                    // File.Replace is atomic and supported on net471.
                    File.Replace(tmpPath, finalPath, destinationBackupFileName: null);
                }
                catch (PlatformNotSupportedException)
                {
                    File.Delete(finalPath);
                    File.Move(tmpPath, finalPath);
                }
            }
            else
            {
                File.Move(tmpPath, finalPath);
            }
#endif
        }
        catch
        {
            // Clean up the tmp file on any failure so we don't leak clutter.
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { /* best effort */ }
            throw;
        }
        // Do not rely on timestamp resolution to invalidate a parsed choice. A
        // rapid rewrite can retain the same LastWriteTimeUtc on some filesystems;
        // removing this exact entry guarantees the next lookup reads the atomic
        // winner that is now on disk. Concurrent writers remain safe: at worst
        // they cause one extra read of the latest complete file.
        _memo.TryRemove(finalPath, out _);
    }

    /// <summary>
    /// Tries a store, swallowing any failure. Use this when the cache is a
    /// best-effort optimisation (benchmark already ran; we'd rather keep the
    /// winner in memory than fail the caller's workflow because the disk is
    /// read-only).
    /// </summary>
    public static bool TryStore(KernelId kernelId, ShapeProfile shape, KernelChoice winner)
    {
        try
        {
            Store(kernelId, shape, winner);
            return true;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Pre-populates the cache in parallel for a known set of kernel/shape
    /// targets. For each target the <paramref name="benchmarker"/> is invoked
    /// only if <see cref="Lookup"/> returns null — so already-cached entries are
    /// skipped. Useful from build-time hooks that want to front-load tuning
    /// cost before the first serving request.
    /// </summary>
    /// <param name="targets">Kernel/shape pairs to ensure are cached.</param>
    /// <param name="benchmarker">Runs the benchmark for a miss; result is
    /// persisted. Delegate must be thread-safe (targets run in parallel).</param>
    /// <param name="ct">Cancellation.</param>
    /// <returns>
    /// A tuple of (number of cache hits, number of fresh benchmarks run, number
    /// of stores that failed to persist). The caller can log these for
    /// diagnostic visibility.
    /// </returns>
    public static async Task<(int hits, int benchmarked, int storeFailures)> WarmupAsync(
        IEnumerable<(KernelId id, ShapeProfile shape)> targets,
        Func<KernelId, ShapeProfile, CancellationToken, Task<KernelChoice?>> benchmarker,
        CancellationToken ct = default)
    {
        if (targets is null)      throw new ArgumentNullException(nameof(targets));
        if (benchmarker is null)  throw new ArgumentNullException(nameof(benchmarker));

        int hits = 0, benchmarked = 0, storeFailures = 0;

        var list = targets as IList<(KernelId, ShapeProfile)> ?? targets.ToList();
        // Parallelise across targets — each benchmark target is independent.
        await Task.WhenAll(list.Select(async t =>
        {
            ct.ThrowIfCancellationRequested();
            var (id, shape) = t;

            if (Lookup(id, shape) is not null)
            {
                Interlocked.Increment(ref hits);
                return;
            }

            var winner = await benchmarker(id, shape, ct).ConfigureAwait(false);
            if (winner is null) return; // Benchmarker skipped this target.

            Interlocked.Increment(ref benchmarked);
            if (!TryStore(id, shape, winner))
                Interlocked.Increment(ref storeFailures);
        })).ConfigureAwait(false);

        return (hits, benchmarked, storeFailures);
    }

    /// <summary>
    /// One-call warmup of every kernel registered in
    /// <see cref="AutotuneKernelCatalog"/> at the supplied representative
    /// shapes. Callers don't need to know Tensors-internal KernelIds or
    /// variant spaces — the catalog supplies both. For each (kernel, shape)
    /// that isn't already cached, every registered variant is benchmarked
    /// and the highest-GFLOPS winner is persisted.
    /// </summary>
    /// <param name="representativeInputShapes">Shapes to warm up each
    /// kernel at. When null, a conservative default set covering common
    /// MLP/transformer matmul dims is used.</param>
    /// <param name="progress">Receives a per-entry progress line
    /// (<c>"warmed {kernel.ToFileStem()} @ {shape} → {variant} ({gflops:F1} GFLOPS)"</c>).</param>
    /// <param name="ct">Cancellation.</param>
    public static Task<AutotuneWarmupReport> WarmupCommonKernelsAsync(
        IEnumerable<int[]>? representativeInputShapes = null,
        IProgress<string>? progress = null,
        CancellationToken ct = default)
    {
        // Lazy-register built-in entries (GEMM variant select, …) the first
        // time any warmup runs. This is idempotent — latched on
        // BuiltInCatalog._registered — so a process only ever benchmarks the
        // shipped kernels once. NOTE: a test that Clear()s the catalog WILL be
        // re-seeded here unless it also latches the registration (call
        // EnsureRegistered then Clear); see AutotuneWarmupTests' fixture.
        BuiltInCatalog.EnsureRegistered();
        return WarmupInternalAsync(
            AutotuneKernelCatalog.Entries,
            representativeInputShapes ?? DefaultRepresentativeShapes(),
            progress,
            ct);
    }

    /// <summary>
    /// Variant of <see cref="WarmupCommonKernelsAsync"/> that limits the
    /// warmup to catalog entries whose <see cref="KernelId.Category"/>
    /// matches <paramref name="category"/>. Use when you only care about
    /// one op family (e.g. <c>"gemm"</c>) and want to skip the rest.
    /// </summary>
    public static Task<AutotuneWarmupReport> WarmupCategoryAsync(
        string category,
        IEnumerable<int[]> representativeInputShapes,
        IProgress<string>? progress = null,
        CancellationToken ct = default)
    {
        if (category is null) throw new ArgumentNullException(nameof(category));
        if (representativeInputShapes is null) throw new ArgumentNullException(nameof(representativeInputShapes));
        BuiltInCatalog.EnsureRegistered();
        return WarmupInternalAsync(
            AutotuneKernelCatalog.EntriesForCategory(category),
            representativeInputShapes,
            progress,
            ct);
    }

    private static async Task<AutotuneWarmupReport> WarmupInternalAsync(
        IReadOnlyList<AutotuneCatalogEntry> entries,
        IEnumerable<int[]> shapes,
        IProgress<string>? progress,
        CancellationToken ct)
    {
        var shapeList = (shapes as IReadOnlyList<int[]>) ?? shapes.ToArray();
        var shapeProfiles = new ShapeProfile[shapeList.Count];
        for (int i = 0; i < shapeList.Count; i++)
            shapeProfiles[i] = new ShapeProfile(shapeList[i]);

        var best = new Dictionary<string, double>();
        int kernelsWarmed = 0;
        var sw = System.Diagnostics.Stopwatch.StartNew();

        // Sequential outer loop (per-variant benchmarking is already the
        // parallel unit of work; running two distinct kernels concurrently
        // on the same cores causes false contention and noise). If we ever
        // want multi-GPU warmup, the catalog entry can internally parallelise
        // across devices.
        foreach (var entry in entries)
        {
            ct.ThrowIfCancellationRequested();
            bool anyFreshBenchmark = false;
            foreach (var shape in shapeProfiles)
            {
                ct.ThrowIfCancellationRequested();
                if (Lookup(entry.Id, shape) is { } existing)
                {
                    best[ReportKey(entry.Id, shape)] = existing.MeasuredGflops;
                    progress?.Report($"cached {entry.Id.ToFileStem()} @ {shape.ToFileStem()} ({existing.Variant}, {existing.MeasuredGflops:F1} GFLOPS)");
                    continue;
                }

                // Benchmark every variant, keep the highest-GFLOPS winner.
                string bestVariant = "";
                double bestGflops = double.NegativeInfinity;
                foreach (var variant in entry.Variants(shape))
                {
                    ct.ThrowIfCancellationRequested();
                    double g = await entry.BenchmarkVariant(shape, variant, ct).ConfigureAwait(false);
                    if (g > bestGflops)
                    {
                        bestGflops = g;
                        bestVariant = variant;
                    }
                }

                if (bestGflops > 0)
                {
                    var choice = new KernelChoice
                    {
                        Variant = bestVariant,
                        MeasuredGflops = bestGflops,
                        // Persist the winner's structured parameters when the entry
                        // supplies them, so tile/block hyperparameters survive the
                        // round-trip (previously only Variant + GFLOPS were stored).
                        Parameters = CopyParameters(entry.ParametersFor?.Invoke(shape, bestVariant)),
                    };
                    TryStore(entry.Id, shape, choice);
                    best[ReportKey(entry.Id, shape)] = bestGflops;
                    anyFreshBenchmark = true;
                    progress?.Report($"warmed {entry.Id.ToFileStem()} @ {shape.ToFileStem()} → {bestVariant} ({bestGflops:F1} GFLOPS)");
                }
            }
            if (anyFreshBenchmark) kernelsWarmed++;
        }
        sw.Stop();
        return new AutotuneWarmupReport(kernelsWarmed, shapeProfiles.Length, sw.Elapsed, best);
    }

    private static string ReportKey(KernelId id, ShapeProfile shape)
        => $"{id.ToFileStem()}@{shape.ToFileStem()}";

    // Copies an entry's parameter map into the KernelChoice's dictionary with the
    // ordinal comparer used everywhere else. A null value would be rejected by the
    // Lookup corruption gate, so null values are normalized to empty strings.
    private static Dictionary<string, string> CopyParameters(
        IReadOnlyDictionary<string, string>? parameters)
    {
        var copy = new Dictionary<string, string>(
            parameters?.Count ?? 0, StringComparer.Ordinal);
        if (parameters is not null)
            foreach (var kv in parameters)
                copy[kv.Key] = kv.Value ?? string.Empty;
        return copy;
    }

    private static int[][] DefaultRepresentativeShapes() => new[]
    {
        // Common MLP / single-token inference shapes. GEMM (M, N, K) is
        // interpreted by each catalog entry. For 2-D input-activation
        // shapes the entry can treat indices as (batch, features).
        new[] { 1, 784 },
        new[] { 32, 784 },
        new[] { 128, 784 },
        new[] { 1, 768 },    // BERT-base hidden dim
        new[] { 32, 768 },
    };

    /// <summary>
    /// Deletes every cache file under the current hardware fingerprint's
    /// directory. Intended for tests and for operators who want to force a
    /// full re-tune (e.g. after a driver upgrade on the same hardware that
    /// might have changed kernel performance).
    /// </summary>
    public static void ClearCurrentHardware()
    {
        try
        {
            string dir = ExtendedLengthDirectory(CacheSubPath(DefaultCachePath, CurrentHardwareFingerprint));
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
        catch
        {
            // Best effort — same rationale as Lookup.
        }
    }

    /// <summary>
    /// Longest canonical key stored under its own file name. Longer keys (typed-evolution identities embed a 64-hex
    /// hash and long shapes) are stored as a readable prefix plus a SHA-256 digest, which bounds the file name so a
    /// cache path stays inside .NET Framework's 260-character MAX_PATH under any ordinary root.
    /// </summary>
    internal const int MaxDirectKeyLength = 96;
    private const int HashedPrefixLength = 40;
    private const char HashSeparator = '~';   // never produced by KernelId/ShapeProfile stems, so no aliasing
    private const string StoredKeyProperty = "CacheKey";
    // Longest file name Store writes next to the entry: ".autotune-" + 32 hex + ".tmp".
    private const int TempFileNameLength = 46;
    // Win32 MAX_PATH (260, including the terminator) bounds a file path; a directory must leave room for an 8.3 name.
    private const int LegacyMaxFilePath = 259;
    private const int LegacyMaxDirectory = 247;

    private static readonly bool _legacyPathLimits =
        RuntimeInformation.IsOSPlatform(OSPlatform.Windows) &&
        RuntimeInformation.FrameworkDescription.StartsWith(".NET Framework", StringComparison.OrdinalIgnoreCase);

    /// <summary>Canonical cache key <c>{kernelStem}__{shapeStem}</c>; stored inside every entry.</summary>
    internal static string CacheKey(KernelId kernelId, ShapeProfile shape)
        => $"{kernelId.ToFileStem()}__{shape.ToFileStem()}";

    /// <summary>File name for <paramref name="key"/>: the key itself when short, else prefix~digest.</summary>
    internal static string FileNameFor(string key)
    {
        if (key.Length <= MaxDirectKeyLength) return key + ".json";
        byte[] digest;
        using (var sha = SHA256.Create()) digest = sha.ComputeHash(Encoding.UTF8.GetBytes(key));
        var sb = new StringBuilder(HashedPrefixLength + 1 + 32 + 5);
        sb.Append(key, 0, HashedPrefixLength).Append(HashSeparator);
        for (int i = 0; i < 16; i++) sb.Append(digest[i].ToString("x2", System.Globalization.CultureInfo.InvariantCulture));
        return sb.Append(".json").ToString();
    }

    private static bool IsHashedFileName(string path) => Path.GetFileName(path).IndexOf(HashSeparator) >= 0;

    /// <summary>
    /// Resolves the full filesystem path for a cache entry:
    /// <c>{DefaultCachePath}/{fingerprint}/{FileNameFor(key)}</c>. On .NET Framework a path that would still exceed
    /// MAX_PATH (a deep cache root) gets the <c>\\?\</c> extended-length prefix, which .NET Framework 4.6.2+
    /// honours; other runtimes have no such limit.
    /// </summary>
    private static string ResolvePath(string key)
        => ExtendedLengthIfNeeded(CacheSubPath(DefaultCachePath, CurrentHardwareFingerprint, FileNameFor(key)));

    /// <summary>Where a key was stored before long keys were hashed (its full stem as the file name).</summary>
    private static string LegacyPath(string key)
        => ExtendedLengthIfNeeded(CacheSubPath(DefaultCachePath, CurrentHardwareFingerprint, key + ".json"));

    /// <summary>
    /// The extended-length form of a cache directory when an entry it can hold needs one. The decision is made for the
    /// longest direct entry name, not the directory's own length, so a recursive delete reaches entries that
    /// <see cref="ResolvePath"/> stored with the <c>\\?\</c> prefix.
    /// </summary>
    private static string ExtendedLengthDirectory(string directory)
    {
        string probe = ExtendedLengthIfNeeded(CacheSubPath(directory, new string('x', MaxDirectKeyLength + ".json".Length)));
        if (!probe.StartsWith(@"\\?\", StringComparison.Ordinal) || directory.StartsWith(@"\\?\", StringComparison.Ordinal))
            return directory;
        string full = Path.GetFullPath(directory);
        return full.StartsWith(@"\\", StringComparison.Ordinal) ? @"\\?\UNC\" + full.Substring(2) : @"\\?\" + full;
    }

    /// <summary>
    /// Joins cache path segments under <paramref name="root"/>. Unlike <see cref="Path.Combine(string[])"/>, a rooted
    /// segment (a key or fingerprint that looks like an absolute path) is refused instead of silently replacing the
    /// root, so an entry can never resolve outside the cache directory.
    /// </summary>
    internal static string CacheSubPath(string root, params string[] segments)
    {
        var path = new StringBuilder(root);
        foreach (string segment in segments)
        {
            if (segment.Length == 0 || Path.IsPathRooted(segment))
                throw new ArgumentException("A cache path segment must be a non-empty relative name.", nameof(segments));
            // Same separator rule as Path.Combine: none after a trailing separator or a bare drive ("C:"), so a
            // drive-relative root keeps resolving beneath that drive's current directory.
            if (path.Length > 0)
            {
                char last = path[path.Length - 1];
                if (last != Path.DirectorySeparatorChar && last != Path.AltDirectorySeparatorChar
                    && last != Path.VolumeSeparatorChar)
                    path.Append(Path.DirectorySeparatorChar);
            }
            path.Append(segment);
        }
        return path.ToString();
    }

    internal static string ExtendedLengthIfNeeded(string path) => ExtendedLengthIfNeeded(path, _legacyPathLimits);

    internal static string ExtendedLengthIfNeeded(string path, bool legacyPathLimits)
    {
        if (!legacyPathLimits || path.StartsWith(@"\\?\", StringComparison.Ordinal)) return path;
        string full;
        // A path legacy handling cannot resolve is left as is; the I/O that uses it reports the failure.
        try { full = Path.GetFullPath(path); }
        catch (ArgumentException) { return path; }
        catch (NotSupportedException) { return path; }
        catch (PathTooLongException) { return path; }
        catch (System.Security.SecurityException) { return path; }
        string? directory = Path.GetDirectoryName(full);
        int longestFile = directory is null ? full.Length
            : directory.Length + 1 + Math.Max(Path.GetFileName(full).Length, TempFileNameLength);
        if (longestFile <= LegacyMaxFilePath && (directory is null || directory.Length <= LegacyMaxDirectory))
            return path;
        if (full.StartsWith(@"\\", StringComparison.Ordinal)) return @"\\?\UNC\" + full.Substring(2);
        return @"\\?\" + full;
    }

    /// <summary>Returns <paramref name="json"/> (a serialized <see cref="KernelChoice"/>) with the key prepended.</summary>
    private static string WithStoredKey(string json, string key)
    {
        using var doc = JsonDocument.Parse(json);
        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = true }))
        {
            writer.WriteStartObject();
            writer.WriteString(StoredKeyProperty, key);
            foreach (JsonProperty property in doc.RootElement.EnumerateObject().Where(p => !p.NameEquals(StoredKeyProperty)))
                property.WriteTo(writer);
            writer.WriteEndObject();
        }
        return Encoding.UTF8.GetString(stream.ToArray());
    }

    private static bool StoredKeyMatches(string json, string key, bool required)
    {
        using var doc = JsonDocument.Parse(json);
        if (doc.RootElement.ValueKind != JsonValueKind.Object) return false;
        if (!doc.RootElement.TryGetProperty(StoredKeyProperty, out JsonElement stored)) return !required;
        return stored.ValueKind == JsonValueKind.String && string.Equals(stored.GetString(), key, StringComparison.Ordinal);
    }
}
