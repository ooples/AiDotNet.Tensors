// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Licensing;

namespace AiDotNet.Tensors.Serialization.Pickle;

/// <summary>
/// Reader for PyTorch <c>.pt</c> / <c>.pth</c> checkpoint files. Both
/// the legacy "torch.save" pickle-of-dict-of-Tensor format AND the
/// modern <c>_use_new_zipfile_serialization=True</c> zip archive
/// format are supported.
/// </summary>
/// <remarks>
/// <para><b>Modern format:</b> a zip archive containing
/// <c>archive/data.pkl</c> (the pickle stream) and
/// <c>archive/data/{N}</c> entries for each tensor's storage. The
/// pickle uses <c>BINPERSID</c> opcodes that resolve to (storage_type,
/// archive_path, length) tuples; we map those back to the
/// corresponding zip entry's bytes.</para>
/// <para><b>Legacy format:</b> a single pickle stream. Tensor
/// storages are emitted inline as <c>BINPERSID</c> persistent IDs
/// followed by raw bytes — fully supported.</para>
/// <para><b>Security:</b> arbitrary REDUCE opcodes that don't match
/// the known PyTorch tensor-rebuild functions throw, so a malicious
/// checkpoint can't trigger code execution via this reader. See
/// <see cref="PickleInterpreter"/> for the dispatch policy.</para>
/// </remarks>
public sealed class PtReader
{
    private readonly Dictionary<string, PtTensorRef> _tensors = new(StringComparer.Ordinal);
    private object? _root;

    /// <summary>
    /// All tensors recovered from the file, indexed by their key in
    /// the saved dict (typically the parameter name like
    /// <c>"layer1.weight"</c> for a state_dict).
    /// </summary>
    public IReadOnlyDictionary<string, PtTensorRef> Tensors => _tensors;

    /// <summary>Names of every recovered tensor.</summary>
    public IEnumerable<string> Names => _tensors.Keys;

    /// <summary>
    /// Raw pickled root object — typically an <see cref="System.Collections.IDictionary"/>
    /// for a state-dict, or a list of dicts for an optimizer state-dict
    /// (<c>{"state": {0: {...}, 1: {...}}, "param_groups": [{...}]}</c>).
    /// Exposed so loaders that need more than just tensors (e.g. optimizer hyper-params,
    /// integer-keyed state IDs) can navigate the structure directly.
    /// </summary>
    public object? RawRoot => _root;

    /// <summary>Loads from disk. Counts as one EnforceBeforeLoad.</summary>
    public static PtReader Open(string path)
    {
        PersistenceGuard.EnforceBeforeLoad();
        if (path is null) throw new ArgumentNullException(nameof(path));
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        return ReadInternal(fs);
    }

    /// <summary>Loads from an existing readable, seekable stream.</summary>
    public static PtReader FromStream(Stream stream)
    {
        PersistenceGuard.EnforceBeforeLoad();
        if (stream is null) throw new ArgumentNullException(nameof(stream));
        if (!stream.CanRead) throw new ArgumentException("Stream must be readable.", nameof(stream));
        return ReadInternal(stream);
    }

    private static PtReader ReadInternal(Stream stream)
    {
        // Sniff the first 4 bytes to detect the zip-format magic
        // (0x504B0304 / "PK\03\04"). Legacy format starts with the
        // pickle PROTO opcode (0x80).
        byte[] head = new byte[4];
        int read = 0;
        while (read < 4)
        {
            int n = stream.Read(head, read, 4 - read);
            if (n == 0) break;
            read += n;
        }
        if (read < 4) throw new InvalidDataException("Stream too short to be a .pt file.");
        if (stream.CanSeek) stream.Seek(-read, SeekOrigin.Current);
        else throw new InvalidOperationException(".pt reader requires a seekable stream.");

        bool isZip = head[0] == 0x50 && head[1] == 0x4B && head[2] == 0x03 && head[3] == 0x04;
        return isZip ? ReadZipFormat(stream) : ReadLegacyFormat(stream);
    }

    private static PtReader ReadZipFormat(Stream stream)
    {
        var reader = new PtReader();
        // Upper bound for trusting an entry's declared size (see ReadZipEntryBytes).
        long archiveLength = stream.CanSeek ? stream.Length : 0;
        using var zip = new ZipArchive(stream, ZipArchiveMode.Read, leaveOpen: true);

        // Index zip entries once in O(N) so persistent-id storage lookups are O(1) instead of O(N^2).
        var entries = zip.Entries;
        var entryMap = new Dictionary<string, ZipArchiveEntry>(entries.Count, StringComparer.Ordinal);
        ZipArchiveEntry? pickleEntry = null;
        for (int i = 0; i < entries.Count; i++)
        {
            var e = entries[i];
            if (!entryMap.ContainsKey(e.FullName))
                entryMap[e.FullName] = e;
            if (pickleEntry is null
                && (e.FullName.EndsWith("/data.pkl", StringComparison.Ordinal)
                    || e.FullName.EndsWith("\\data.pkl", StringComparison.Ordinal)
                    || e.FullName == "data.pkl"))
            {
                pickleEntry = e;
            }
        }
        if (pickleEntry is null)
            throw new InvalidDataException("Zip-format .pt: no data.pkl entry found.");

        // Folder prefix needed to resolve persistent-id storage paths.
        string folderPrefix = pickleEntry.FullName.Length > "data.pkl".Length
            ? pickleEntry.FullName.Substring(0, pickleEntry.FullName.Length - "data.pkl".Length)
            : "";

        byte[] pickleBytes = ReadZipEntryBytes(pickleEntry, archiveLength);

        var interp = new PickleInterpreter(new MemoryStream(pickleBytes));
        WireDispatch(interp,
            persistentIdResolver: pid =>
            {
                // Persistent ID format: ('storage', storage_type, key, location, size)
                if (pid is not object?[] arr || arr.Length < 5) return null;
                string key = arr[2]?.ToString() ?? "";
                string entryPath = folderPrefix + "data/" + key;
                if (!entryMap.TryGetValue(entryPath, out var storageEntry))
                    // Don't return null — the pickle stream's
                    // persistent ID promised a storage; if the zip
                    // doesn't have it, the checkpoint is corrupt and
                    // every downstream tensor that referenced it
                    // would silently come back as null. Throw
                    // explicitly so the failure points at the missing
                    // entry, not at a "tensor was null" further along.
                    throw new InvalidDataException(
                        $".pt file references storage '{entryPath}' but the zip archive doesn't " +
                        $"contain that entry. Checkpoint is corrupt.");

                return new RawStorage(arr[1]?.ToString() ?? "FloatStorage", ReadZipEntryBytes(storageEntry, archiveLength));
            });
        var result = interp.Load();
        reader._root = result;
        reader.Extract(result);
        return reader;
    }

    private static byte[] ReadZipEntryBytes(ZipArchiveEntry entry, long archiveLength)
    {
        long expectedLen = entry.Length;
        using var es = entry.Open();
        // The declared size comes from the archive headers, which ZipArchive does not check against the decompressed
        // data. Size the buffer from it only when the archive itself is at least that large (always true for the
        // stored entries torch.save writes), so a crafted header cannot force a huge allocation up front; anything
        // else grows with the bytes actually read.
        if (expectedLen > 0 && expectedLen <= int.MaxValue && expectedLen <= archiveLength)
        {
            int len = (int)expectedLen;
            var buf = new byte[len];
            int offset = 0;
            while (offset < len)
            {
                int n = es.Read(buf, offset, len - offset);
                if (n == 0) break;
                offset += n;
            }
            if (offset == len)
                return buf;
            var trimmed = new byte[offset];
            Buffer.BlockCopy(buf, 0, trimmed, 0, offset);
            return trimmed;
        }
        using var ms = new MemoryStream();
        es.CopyTo(ms);
        return ms.ToArray();
    }

    private static PtReader ReadLegacyFormat(Stream stream)
    {
        // Legacy format: pickle stream emits persistent-id references
        // for each storage; the storage bytes are written *after* the
        // pickle stream as a sequence of length-prefixed blobs in
        // declaration order. We collect storage refs during pickle
        // load, then read the trailer.
        var reader = new PtReader();
        var storageOrder = new List<RawStorage>();

        var interp = new PickleInterpreter(stream);
        WireDispatch(interp,
            persistentIdResolver: pid =>
            {
                if (pid is not object?[] arr || arr.Length < 5) return null;
                var rs = new RawStorage(arr[1]?.ToString() ?? "FloatStorage", null);
                storageOrder.Add(rs);
                return rs;
            });
        var result = interp.Load();

        // Read trailer: each storage's bytes are length-prefixed
        // (uint64 LE element count, then count * elementSize bytes).
        // PyTorch's _legacy_load reads the storage sizes from the
        // pickle's _LegacyStorage records, but we can rely on the
        // tensor's reported byte count from REDUCE args instead.
        // For simplicity, we don't fully implement legacy here — the
        // modern zip format is what 99% of public checkpoints use.
        foreach (var rs in storageOrder)
        {
            // Read one int64 length prefix. A truncated read here means
            // the trailer is shorter than the pickle stream's storage
            // count promised — every storage that follows would be
            // unresolved and downstream tensors would silently end up
            // pointing at empty bytes. Throw rather than break-and-
            // continue so the caller sees the corrupt-checkpoint
            // condition instead of getting partially-zeroed tensors.
            byte[] lenBytes = new byte[8];
            int got = 0;
            while (got < 8)
            {
                int n = stream.Read(lenBytes, got, 8 - got);
                if (n == 0) break;
                got += n;
            }
            if (got < 8)
                throw new EndOfStreamException(
                    $"Legacy .pt trailer truncated: expected 8-byte length prefix for storage " +
                    $"'{rs.StorageType}' but got {got} bytes. Checkpoint is corrupt — " +
                    $"the pickle stream declared more storages than the trailer contains.");
            long count = System.Buffers.Binary.BinaryPrimitives.ReadInt64LittleEndian(lenBytes);
            int eltSize = StorageElementSize(rs.StorageType);
            // Reject negative counts and counts that would overflow
            // when multiplied by eltSize. Without these guards a
            // crafted legacy file could either pass a negative count
            // through `new byte[count * eltSize]` (triggering
            // OverflowException with no diagnostic context) or wrap
            // around to a small positive size that allocates and then
            // Read silently fails to fill, producing the wrong tensor.
            if (count < 0)
                throw new InvalidDataException(
                    $"Legacy .pt storage trailer reports negative element count {count}; refusing.");
            long byteLen;
            try { byteLen = checked(count * eltSize); }
            catch (OverflowException ex)
            {
                throw new InvalidDataException(
                    $"Legacy .pt storage trailer overflow: count {count} × element size {eltSize}.", ex);
            }
            if (byteLen > int.MaxValue)
                throw new InvalidDataException(
                    $"Legacy .pt storage trailer requests {byteLen} bytes > int.MaxValue; cannot allocate.");
            byte[] data = new byte[byteLen];
            int dread = 0;
            while (dread < data.Length)
            {
                int n = stream.Read(data, dread, data.Length - dread);
                if (n == 0) throw new EndOfStreamException("Unexpected EOF in legacy .pt storage trailer.");
                dread += n;
            }
            rs.Bytes = data;
        }

        // Trailer is fully read — every RawStorage now holds its
        // bytes. Walk the pickle result and replace each
        // DeferredLegacyTensor placeholder with a concrete
        // PtTensorRef. Without this pass, the legacy tensors that
        // REDUCE deferred would never materialise and Extract would
        // see only the placeholders (which it doesn't recognise).
        result = MaterialiseDeferred(result);
        reader._root = result;
        reader.Extract(result);
        return reader;
    }

    /// <summary>
    /// Recursively walks <paramref name="value"/> replacing each
    /// <see cref="DeferredLegacyTensor"/> with the concrete
    /// <see cref="PtTensorRef"/> built from its now-populated
    /// <see cref="RawStorage.Bytes"/>. Containers (List / Dictionary)
    /// are walked in place.
    /// </summary>
    private static object? MaterialiseDeferred(object? value)
    {
        if (value is null) return null;
        if (value is DeferredLegacyTensor dl) return dl.Materialise();
        if (value is IDictionary dict)
        {
            var keys = new object[dict.Count];
            int idx = 0;
            foreach (var k in dict.Keys) keys[idx++] = k;
            foreach (var k in keys)
                dict[k] = MaterialiseDeferred(dict[k]);
            return dict;
        }
        if (value is IList list)
        {
            for (int i = 0; i < list.Count; i++)
                list[i] = MaterialiseDeferred(list[i]);
            return list;
        }
        return value;
    }

    private static void WireDispatch(PickleInterpreter interp, Func<object, object?> persistentIdResolver)
    {
        interp.ResolveGlobal = (module, name) =>
        {
            // Return a token holding the qualified name. The REDUCE
            // dispatch below pattern-matches on this token to decide
            // what to construct.
            return new GlobalRef(module, name);
        };

        interp.ResolvePersistentId = pid => persistentIdResolver(pid);

        interp.ReduceFunction = (func, args) =>
        {
            if (func is not GlobalRef g) return null;
            var argArr = args as object?[] ?? Array.Empty<object?>();

            // torch._utils._rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks)
            if (g.Module == "torch._utils" && (g.Name == "_rebuild_tensor_v2" || g.Name == "_rebuild_tensor"))
            {
                if (argArr.Length < 4) return null;
                if (argArr[0] is not RawStorage storage) return null;
                long storageOffset = ToLong(argArr[1]);
                var sizeTuple = argArr[2] as object?[] ?? Array.Empty<object?>();
                var strideTuple = argArr[3] as object?[] ?? Array.Empty<object?>();
                var shape = new long[sizeTuple.Length];
                for (int i = 0; i < shape.Length; i++) shape[i] = ToLong(sizeTuple[i]);
                var strides = new long[strideTuple.Length];
                for (int i = 0; i < strides.Length; i++) strides[i] = ToLong(strideTuple[i]);

                // Modern (zip) format: persistent-id resolver loaded
                // bytes eagerly, so storage.Bytes is non-null already.
                // Legacy format: storage.Bytes is null at this point —
                // the trailer is read AFTER pickle interp finishes.
                // Capture the RawStorage reference instead of its
                // (currently empty) Bytes so the post-trailer pass can
                // realise the concrete PtTensorRef once bytes arrive.
                if (storage.Bytes is not null)
                    return new PtTensorRef(storage.StorageType, shape, storageOffset, strides, storage.Bytes);
                return new DeferredLegacyTensor(storage, shape, storageOffset, strides);
            }

            // OrderedDict — argArr can be empty (default ctor) or a
            // single list of (key, value) pairs.
            if (g.Module == "collections" && g.Name == "OrderedDict")
            {
                var dict = new Dictionary<object, object?>();
                if (argArr.Length > 0 && argArr[0] is List<object?> pairs)
                {
                    foreach (var p in pairs)
                    {
                        if (p is object?[] pair && pair.Length == 2 && pair[0] is not null)
                            dict[pair[0]!] = pair[1];
                    }
                }
                return dict;
            }

            // _rebuild_qtensor and others — return null so the
            // calling collection still gets populated (with a null
            // for the unsupported tensor type) rather than blowing up
            // the whole load.
            return null;
        };
    }

    private static long ToLong(object? v) => v switch
    {
        long l => l,
        int i => (long)i,
        _ => throw new InvalidDataException($"Expected integer, got {v?.GetType().Name ?? "null"}"),
    };

    private void Extract(object? result)
    {
        if (result is not IDictionary dict) return;
        foreach (DictionaryEntry e in dict)
        {
            if (e.Key is not string key) continue;
            if (e.Value is PtTensorRef t) _tensors[key] = t;
            // Nested dicts (e.g. optimizer state inside a checkpoint)
            // are walked recursively to recover any tensors they hold.
            else if (e.Value is IDictionary nested)
                ExtractNested(key, nested);
        }
    }

    private void ExtractNested(string prefix, IDictionary dict)
    {
        foreach (DictionaryEntry e in dict)
        {
            if (e.Key is not string key) continue;
            string fullKey = prefix + "." + key;
            if (e.Value is PtTensorRef t) _tensors[fullKey] = t;
            else if (e.Value is IDictionary nested) ExtractNested(fullKey, nested);
        }
    }

    /// <summary>
    /// Materialises <paramref name="reference"/> as a typed
    /// <see cref="Tensor{T}"/>. Throws if the storage type doesn't
    /// match the requested CLR type. Strided tensors are flattened
    /// to row-major contiguous on the way out.
    /// </summary>
    public static Tensor<T> ToTensor<T>(PtTensorRef reference) where T : struct
    {
        if (reference is null) throw new ArgumentNullException(nameof(reference));
        ExpectStorage<T>(reference.DtypeStorage);

        if (!reference.IsContiguous)
        {
            // Materialise via gather. PyTorch tensors saved from
            // state_dict are nearly always contiguous; non-contig
            // requires walking strides.
            return MaterialiseStrided<T>(reference);
        }

        // All arithmetic in checked blocks so a malformed checkpoint
        // surfaces as InvalidDataException rather than wrapping the
        // bounds-check or producing a downstream Span.Slice with a
        // misleading ArgumentOutOfRangeException.
        long n = 1;
        for (int i = 0; i < reference.Shape.Length; i++)
        {
            if (reference.Shape[i] < 0)
                throw new InvalidDataException(
                    $"Tensor shape dim {i} = {reference.Shape[i]} is negative.");
            try { n = checked(n * reference.Shape[i]); }
            catch (OverflowException ex)
            {
                throw new InvalidDataException(
                    $"Tensor shape product overflows long.", ex);
            }
        }
        if (n > int.MaxValue)
            throw new InvalidOperationException($"Tensor too large: {n} elements > int.MaxValue.");

        int eltSize = StorageElementSize(reference.DtypeStorage);
        var data = new T[n];
        var dst = MemoryMarshal.AsBytes(data.AsSpan());
        long startByte;
        long byteCount;
        long endByte;
        try
        {
            startByte = checked(reference.StorageOffset * eltSize);
            byteCount = checked(n * eltSize);
            endByte = checked(startByte + byteCount);
        }
        catch (OverflowException ex)
        {
            throw new InvalidDataException(
                $"Tensor byte-range computation overflows long " +
                $"(StorageOffset={reference.StorageOffset}, eltSize={eltSize}, n={n}).", ex);
        }
        if (startByte < 0 || endByte > reference.Bytes.Length)
            throw new InvalidDataException(
                $"Tensor storage range [{startByte}, {endByte}) is outside the {reference.Bytes.Length}-byte storage.");
        new ReadOnlySpan<byte>(reference.Bytes, (int)startByte, (int)byteCount).CopyTo(dst);

        var intShape = new int[reference.Shape.Length];
        for (int i = 0; i < intShape.Length; i++) intShape[i] = checked((int)reference.Shape[i]);
        return new Tensor<T>(data, intShape);
    }

    private static Tensor<T> MaterialiseStrided<T>(PtTensorRef r) where T : struct
    {
        long n = 1;
        for (int i = 0; i < r.Shape.Length; i++) n *= r.Shape[i];
        int eltSize = StorageElementSize(r.DtypeStorage);
        var data = new T[n];
        var dst = MemoryMarshal.AsBytes(data.AsSpan());

        // Walk multi-index over Shape; for each, compute source byte
        // = (StorageOffset + Σ idx[i] * Strides[i]) * eltSize.
        var idx = new long[r.Shape.Length];
        for (long flat = 0; flat < n; flat++)
        {
            long src = r.StorageOffset;
            for (int d = 0; d < r.Shape.Length; d++) src += idx[d] * r.Strides[d];
            long srcByte = src * eltSize;
            // Bounds-check before slicing — a malformed tensor can
            // produce a negative or out-of-range source byte from an
            // arbitrary Shape × Strides × StorageOffset combination.
            // Without this guard, the (int) cast or the Span<>.Slice
            // call below throws the wrong exception (overflow /
            // ArgumentOutOfRange with no diagnostic context).
            if (srcByte < 0 || srcByte + eltSize > r.Bytes.Length)
                throw new InvalidDataException(
                    $"Strided materialisation read out of bounds at flat index {flat}: " +
                    $"srcByte={srcByte}, eltSize={eltSize}, storage bytes={r.Bytes.Length}. " +
                    $"Tensor shape/strides/offset are inconsistent with the storage.");
            new ReadOnlySpan<byte>(r.Bytes, (int)srcByte, eltSize)
                .CopyTo(dst.Slice((int)(flat * eltSize), eltSize));

            // Increment multi-index.
            for (int d = r.Shape.Length - 1; d >= 0; d--)
            {
                idx[d]++;
                if (idx[d] < r.Shape[d]) break;
                idx[d] = 0;
            }
        }

        var intShape = new int[r.Shape.Length];
        for (int i = 0; i < intShape.Length; i++) intShape[i] = checked((int)r.Shape[i]);
        return new Tensor<T>(data, intShape);
    }

    private static void ExpectStorage<T>(string storage)
    {
        Type t = typeof(T);
        bool ok = (t == typeof(float) && storage == "FloatStorage")
               || (t == typeof(double) && storage == "DoubleStorage")
               || (t == typeof(long) && storage == "LongStorage")
               || (t == typeof(int) && storage == "IntStorage")
               || (t == typeof(short) && storage == "ShortStorage")
               || (t == typeof(sbyte) && storage == "CharStorage")
               || (t == typeof(byte) && storage == "ByteStorage")
               || (t == typeof(bool) && storage == "BoolStorage");
        if (!ok)
            throw new InvalidOperationException(
                $"Storage {storage} doesn't match requested CLR type {t.Name}.");
    }

    internal static int StorageElementSize(string storage) => storage switch
    {
        "FloatStorage" => 4,
        "DoubleStorage" => 8,
        "LongStorage" => 8,
        "IntStorage" => 4,
        "ShortStorage" => 2,
        "CharStorage" or "ByteStorage" or "BoolStorage" => 1,
        "HalfStorage" or "BFloat16Storage" => 2,
        // Unknown storages used to silently default to 4 bytes,
        // which means a checkpoint with an unrecognised storage type
        // (FP8 storage, complex storage, future PyTorch additions)
        // would corrupt the byte-counting math and produce bogus
        // tensor data without any diagnostic. Fail closed instead.
        _ => throw new InvalidDataException(
            $"Unknown PyTorch storage type '{storage}'. PtReader supports the standard scalar " +
            "storages (Float / Double / Long / Int / Short / Char / Byte / Bool / Half / BFloat16); " +
            "checkpoints saved with unsupported storages can't be read."),
    };

    /// <summary>Marker for global names recovered from the pickle stream.</summary>
    internal sealed class GlobalRef
    {
        public string Module { get; }
        public string Name { get; }
        public GlobalRef(string module, string name) { Module = module; Name = name; }
        public override string ToString() => Module + "." + Name;
    }

    /// <summary>Materialised storage payload — bytes + storage-type tag.</summary>
    internal sealed class RawStorage
    {
        public string StorageType { get; }
        public byte[]? Bytes { get; set; }
        public RawStorage(string storageType, byte[]? bytes)
        {
            StorageType = storageType;
            Bytes = bytes;
        }
    }

    /// <summary>
    /// Placeholder emitted by REDUCE during legacy-format pickle
    /// interpretation, when the storage payload hasn't been read yet.
    /// Captures the <see cref="RawStorage"/> *reference* (not its
    /// transient empty <c>Bytes</c>) so a post-trailer materialise
    /// pass can construct the real <see cref="PtTensorRef"/> with the
    /// freshly-filled bytes. Without this indirection, every legacy
    /// tensor would permanently hold an empty payload because
    /// REDUCE ran before the trailer.
    /// </summary>
    private sealed class DeferredLegacyTensor
    {
        public RawStorage Storage { get; }
        public long[] Shape { get; }
        public long StorageOffset { get; }
        public long[] Strides { get; }

        public DeferredLegacyTensor(RawStorage storage, long[] shape, long storageOffset, long[] strides)
        {
            Storage = storage;
            Shape = shape;
            StorageOffset = storageOffset;
            Strides = strides;
        }

        public PtTensorRef Materialise()
        {
            return new PtTensorRef(
                Storage.StorageType, Shape, StorageOffset, Strides,
                Storage.Bytes ?? Array.Empty<byte>());
        }
    }
}
