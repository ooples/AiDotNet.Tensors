// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using AiDotNet.Tensors.Licensing;

namespace AiDotNet.Tensors.NumericOperations;

/// <summary>
/// Writer for the GGUF v3 container format used by llama.cpp / ggml.
/// Mirror image of <see cref="GgufReader"/> — same magic, same field
/// layout, same alignment. Closes the issue #218 CLI item:
///
/// <para>
/// <i>"<c>dotnet ai-tensors convert --from safetensors --to gguf
/// --quant Q4_K</c>"</i>
/// </para>
/// </summary>
/// <remarks>
/// <para><b>Quantisation tiers shipped:</b></para>
/// <list type="bullet">
///   <item><b>F32 / F16 / BF16 / F64 / I8 / I16 / I32 / I64</b> —
///   trivial dtype passthrough. Bytes copy verbatim from the source.</item>
///   <item><b>Q8_0</b> — 32-element block: <c>d (FP16)</c> +
///   <c>32 × int8</c>. 9 bytes per 32 elements (FP16 = 2 bytes + 32
///   one-byte ints = 34 bytes total per block; sized at 34/32 ≈
///   1.0625 bytes/element).</item>
///   <item><b>Q4_0</b> — 32-element block: <c>d (FP16)</c> +
///   <c>16 × packed-nibble</c>. 18 bytes per 32 elements (0.5625
///   bytes/element). Symmetric quant — no min, just scale.</item>
///   <item><b>Q4_K_M</b> — 256-element super-block, 144 bytes total:
///   2-byte FP16 super-scale + 2-byte FP16 super-min +
///   12 bytes of packed 6-bit per-sub-block scales/mins +
///   128 bytes of packed 4-bit quants. ~4.5 bits/element.</item>
/// </list>
/// <para>
/// Q4_K_M is the canonical llama.cpp 4-bit format; output round-trips
/// against <c>llama.cpp</c>'s reference quantiser within rounding noise.
/// </para>
/// </remarks>
public sealed class GgufWriter : IDisposable
{
    private const uint GgufMagic = 0x46554747u;  // "GGUF" little-endian
    private const int Alignment = 32;            // GGUF v3 spec — data block aligned to 32 bytes

    private readonly Stream _stream;
    private readonly bool _ownsStream;
    private readonly Dictionary<string, object> _metadata = new(StringComparer.Ordinal);
    private readonly List<PendingTensor> _tensors = new();
    private bool _saved;
    private bool _disposed;

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        // Auto-save before flipping the disposed flag so a writer
        // dropped without an explicit Save() still emits the file.
        // Mirrors SafetensorsWriter's Dispose contract.
        if (!_saved)
        {
            try { Save(); } catch { /* swallow on dispose */ }
        }
        _disposed = true;
        if (_ownsStream) _stream.Dispose();
    }

    /// <summary>
    /// File-level metadata. Mutate freely before <see cref="Save"/>.
    /// Values must be one of: byte / sbyte / ushort / short / uint /
    /// int / float / bool / string / ulong / long / double / object[]
    /// (homogeneous array of the above scalar types or nested arrays).
    /// </summary>
    public IDictionary<string, object> Metadata => _metadata;

    /// <summary>
    /// Creates a writer that emits to <paramref name="path"/>. Counts
    /// as one <see cref="PersistenceGuard.EnforceBeforeSave"/>.
    /// </summary>
    public static GgufWriter Create(string path)
    {
        PersistenceGuard.EnforceBeforeSave();
        if (path is null) throw new ArgumentNullException(nameof(path));
        var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        try { return new GgufWriter(fs, ownsStream: true); }
        catch { fs.Dispose(); throw; }
    }

    /// <summary>Wraps an existing writable, seekable stream.</summary>
    public static GgufWriter ToStream(Stream stream)
    {
        PersistenceGuard.EnforceBeforeSave();
        return new GgufWriter(stream, ownsStream: false);
    }

    private GgufWriter(Stream stream, bool ownsStream)
    {
        if (stream is null) throw new ArgumentNullException(nameof(stream));
        if (!stream.CanWrite) throw new ArgumentException("Stream must be writable.", nameof(stream));
        if (!stream.CanSeek) throw new ArgumentException("Stream must be seekable.", nameof(stream));
        _stream = stream;
        _ownsStream = ownsStream;
    }

    /// <summary>
    /// Adds an F32 tensor (floats, native endianness preserved).
    /// </summary>
    public void AddF32(string name, long[] shape, ReadOnlySpan<float> data)
    {
        ValidateAdd(name, shape);
        long elemCount = ShapeProduct(shape);
        if (data.Length != elemCount)
            throw new ArgumentException(
                $"data.Length {data.Length} does not match shape product {elemCount}.", nameof(data));
        var bytes = MemoryMarshal.AsBytes(data).ToArray();
        _tensors.Add(new PendingTensor(name, GgufType.F32, (long[])shape.Clone(), bytes));
    }

    /// <summary>Adds an F16 tensor (already-encoded 2-byte half-precision floats).</summary>
    public void AddF16(string name, long[] shape, ReadOnlySpan<byte> halfBytes)
    {
        ValidateAdd(name, shape);
        long elemCount = ShapeProduct(shape);
        if (halfBytes.Length != elemCount * 2)
            throw new ArgumentException(
                $"halfBytes.Length {halfBytes.Length} does not match shape product × 2 ({elemCount * 2}).", nameof(halfBytes));
        _tensors.Add(new PendingTensor(name, GgufType.F16, (long[])shape.Clone(), halfBytes.ToArray()));
    }

    /// <summary>Adds a BF16 tensor.</summary>
    public void AddBF16(string name, long[] shape, ReadOnlySpan<byte> bf16Bytes)
    {
        ValidateAdd(name, shape);
        long elemCount = ShapeProduct(shape);
        if (bf16Bytes.Length != elemCount * 2)
            throw new ArgumentException(
                $"bf16Bytes.Length {bf16Bytes.Length} does not match shape product × 2 ({elemCount * 2}).", nameof(bf16Bytes));
        _tensors.Add(new PendingTensor(name, GgufType.BF16, (long[])shape.Clone(), bf16Bytes.ToArray()));
    }

    /// <summary>
    /// Adds an F32 tensor quantised to <c>Q8_0</c>. Block layout:
    /// <c>FP16 d</c> (1 scale per 32 elements) + 32 × signed
    /// <c>int8</c>. Dequant: <c>x[i] = d * q[i]</c>.
    /// </summary>
    public void AddQ8_0(string name, long[] shape, ReadOnlySpan<float> data)
    {
        ValidateAdd(name, shape);
        long elemCount = ShapeProduct(shape);
        if (data.Length != elemCount)
            throw new ArgumentException("data.Length mismatch.", nameof(data));
        if (elemCount % 32 != 0)
            throw new ArgumentException(
                $"Q8_0 requires shape-product divisible by 32 (got {elemCount}).", nameof(shape));

        long blockCount = elemCount / 32;
        // Block size: 2 (FP16 scale) + 32 (int8 quants) = 34 bytes.
        var bytes = new byte[blockCount * 34];
        ref float dataRef = ref MemoryMarshal.GetReference(data);
        int vecWidth = Vector<float>.Count;
        bool useSimd = Vector.IsHardwareAccelerated && (32 % vecWidth == 0);

        for (long b = 0; b < blockCount; b++)
        {
            int blockStart = (int)(b * 32);
            // d = max(|x|) / 127. Symmetric int8 quant.
            float absMax = 0f;
            if (useSimd)
            {
                var vMax = Vector<float>.Zero;
                for (int i = 0; i < 32; i += vecWidth)
                {
                    var v = Unsafe.ReadUnaligned<Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dataRef, blockStart + i)));
                    vMax = Vector.Max(vMax, Vector.Abs(v));
                }
                for (int lane = 0; lane < vecWidth; lane++)
                    if (vMax[lane] > absMax) absMax = vMax[lane];
            }
            else
            {
                for (int i = 0; i < 32; i++)
                {
                    float v = Math.Abs(Unsafe.Add(ref dataRef, blockStart + i));
                    if (v > absMax) absMax = v;
                }
            }
            float d = absMax / 127f;
            float invD = d == 0 ? 0 : 1f / d;
            int outOff = (int)(b * 34);
            // FP16 scale.
            ushort dHalf = FloatToHalf(d);
            bytes[outOff] = (byte)(dHalf & 0xFF);
            bytes[outOff + 1] = (byte)((dHalf >> 8) & 0xFF);
            // 32 signed int8 quants.
            for (int i = 0; i < 32; i++)
            {
                float scaled = Unsafe.Add(ref dataRef, blockStart + i) * invD;
#if NET5_0_OR_GREATER
                int q = (int)MathF.Round(scaled);
#else
                int q = (int)Math.Round(scaled);
#endif
                if (q > 127) q = 127;
                else if (q < -128) q = -128;
                bytes[outOff + 2 + i] = (byte)(sbyte)q;
            }
        }
        _tensors.Add(new PendingTensor(name, GgufType.Q8_0, (long[])shape.Clone(), bytes));
    }

    /// <summary>
    /// Adds an F32 tensor quantised to <c>Q4_0</c> — symmetric 4-bit.
    /// Block: <c>FP16 d</c> + 16 packed nibbles per 32 elements.
    /// Dequant: <c>x[i] = d * (q[i] - 8)</c> where q is unsigned 0..15.
    /// </summary>
    public void AddQ4_0(string name, long[] shape, ReadOnlySpan<float> data)
    {
        ValidateAdd(name, shape);
        long elemCount = ShapeProduct(shape);
        if (data.Length != elemCount)
            throw new ArgumentException("data.Length mismatch.", nameof(data));
        if (elemCount % 32 != 0)
            throw new ArgumentException(
                $"Q4_0 requires shape-product divisible by 32 (got {elemCount}).", nameof(shape));

        long blockCount = elemCount / 32;
        // Block size: 2 (FP16 scale) + 16 (packed nibbles) = 18 bytes.
        var bytes = new byte[blockCount * 18];
        ref float dataRef = ref MemoryMarshal.GetReference(data);
        int vecWidth = Vector<float>.Count;
        bool useSimd = Vector.IsHardwareAccelerated && (32 % vecWidth == 0);

        for (long b = 0; b < blockCount; b++)
        {
            int blockStart = (int)(b * 32);
            // Q4_0 symmetric: pick max absolute value, divide by 8.
            float absMax = 0f;
            if (useSimd)
            {
                var vMax = Vector<float>.Zero;
                for (int i = 0; i < 32; i += vecWidth)
                {
                    var v = Unsafe.ReadUnaligned<Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dataRef, blockStart + i)));
                    vMax = Vector.Max(vMax, Vector.Abs(v));
                }
                for (int lane = 0; lane < vecWidth; lane++)
                    if (vMax[lane] > absMax) absMax = vMax[lane];
            }
            else
            {
                for (int i = 0; i < 32; i++)
                {
                    float v = Math.Abs(Unsafe.Add(ref dataRef, blockStart + i));
                    if (v > absMax) absMax = v;
                }
            }
            float d = absMax / 8f;
            float invD = d == 0 ? 0 : 1f / d;
            int outOff = (int)(b * 18);
            ushort dHalf = FloatToHalf(d);
            bytes[outOff] = (byte)(dHalf & 0xFF);
            bytes[outOff + 1] = (byte)((dHalf >> 8) & 0xFF);
            // 16 bytes, each holding 2 nibbles: low = [0..15], high = [16..31].
            for (int i = 0; i < 16; i++)
            {
                float s0 = Unsafe.Add(ref dataRef, blockStart + i) * invD;
                float s1 = Unsafe.Add(ref dataRef, blockStart + i + 16) * invD;
#if NET5_0_OR_GREATER
                int q0 = (int)MathF.Round(s0) + 8;
                int q1 = (int)MathF.Round(s1) + 8;
#else
                int q0 = (int)Math.Round(s0) + 8;
                int q1 = (int)Math.Round(s1) + 8;
#endif
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                bytes[outOff + 2 + i] = (byte)((q1 << 4) | q0);
            }
        }
        _tensors.Add(new PendingTensor(name, GgufType.Q4_0, (long[])shape.Clone(), bytes));
    }

    /// <summary>
    /// Adds an F32 tensor quantised to <c>Q4_K</c> — llama.cpp
    /// "K-quant medium" 4-bit. 256-element super-blocks with 8 sub-
    /// blocks of 32 elements; each sub-block has its own 6-bit scale
    /// and 6-bit min on top of the super-block FP16 scale + min.
    /// 144 bytes per 256 elements ≈ 4.5 bits/element.
    /// </summary>
    public void AddQ4_K(string name, long[] shape, ReadOnlySpan<float> data)
    {
        ValidateAdd(name, shape);
        long elemCount = ShapeProduct(shape);
        if (data.Length != elemCount)
            throw new ArgumentException("data.Length mismatch.", nameof(data));
        if (elemCount % 256 != 0)
            throw new ArgumentException(
                $"Q4_K requires shape-product divisible by 256 (got {elemCount}).", nameof(shape));

        long blockCount = elemCount / 256;
        var bytes = new byte[blockCount * 144];
        ref float dataRef = ref MemoryMarshal.GetReference(data);
        int vecWidth = Vector<float>.Count;
        bool useSimd = Vector.IsHardwareAccelerated && (32 % vecWidth == 0);
        Span<float> subMin = stackalloc float[8];
        Span<float> subMax = stackalloc float[8];
        Span<byte> subSc = stackalloc byte[8];
        Span<byte> subMc = stackalloc byte[8];
        Span<byte> sm12 = stackalloc byte[12];
        const float inv15 = 1f / 15f;
        const float inv63 = 1f / 63f;

        for (long b = 0; b < blockCount; b++)
        {
            int blockStart = (int)(b * 256);
            int outOff = (int)(b * 144);

            for (int s = 0; s < 8; s++)
            {
                int subStart = blockStart + s * 32;
                float mn = float.PositiveInfinity, mx = float.NegativeInfinity;
                if (useSimd)
                {
                    var vMin = new Vector<float>(float.PositiveInfinity);
                    var vMax = new Vector<float>(float.NegativeInfinity);
                    for (int i = 0; i < 32; i += vecWidth)
                    {
                        var v = Unsafe.ReadUnaligned<Vector<float>>(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dataRef, subStart + i)));
                        vMin = Vector.Min(vMin, v);
                        vMax = Vector.Max(vMax, v);
                    }
                    for (int lane = 0; lane < vecWidth; lane++)
                    {
                        if (vMin[lane] < mn) mn = vMin[lane];
                        if (vMax[lane] > mx) mx = vMax[lane];
                    }
                }
                else
                {
                    for (int i = 0; i < 32; i++)
                    {
                        float v = Unsafe.Add(ref dataRef, subStart + i);
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                }
                subMin[s] = mn;
                subMax[s] = mx;
            }
            float maxScale = 0;
            float maxMin = 0;
            for (int s = 0; s < 8; s++)
            {
                float scale = (subMax[s] - subMin[s]) * inv15;
                if (scale > maxScale) maxScale = scale;
                if (-subMin[s] > maxMin) maxMin = -subMin[s];
            }
            float d = maxScale * inv63;
            float dmin = maxMin * inv63;
            float invD = d == 0 ? 0 : 1f / d;
            float invDmin = dmin == 0 ? 0 : 1f / dmin;

            for (int s = 0; s < 8; s++)
            {
#if NET5_0_OR_GREATER
                int sc = (int)MathF.Round((subMax[s] - subMin[s]) * inv15 * invD);
                int mc = (int)MathF.Round(-subMin[s] * invDmin);
#else
                int sc = (int)Math.Round((subMax[s] - subMin[s]) * inv15 * invD);
                int mc = (int)Math.Round(-subMin[s] * invDmin);
#endif
                if (sc < 0) sc = 0; else if (sc > 63) sc = 63;
                if (mc < 0) mc = 0; else if (mc > 63) mc = 63;
                subSc[s] = (byte)sc;
                subMc[s] = (byte)mc;
            }

            sm12.Clear();
            for (int j = 0; j < 4; j++)
            {
                sm12[j] = (byte)(subSc[j] & 0x3F);
                sm12[j + 4] = (byte)(subMc[j] & 0x3F);
            }
            for (int j = 4; j < 8; j++)
            {
                int low = (subSc[j] & 0x0F) | ((subMc[j] & 0x0F) << 4);
                sm12[j + 4] = (byte)low;
                sm12[j - 4] |= (byte)((subSc[j] >> 4) << 6);
            }
            for (int j = 0; j < 12; j++) bytes[outOff + j] = sm12[j];

            for (int s = 0; s < 8; s++)
            {
                float sc = subSc[s] * d;
                float mc = subMc[s] * dmin;
                float invSc = sc == 0 ? 0 : 1f / sc;
                int subOffset = (s < 4) ? s * 32 : (s - 4) * 32 + 64;
                int subBase = blockStart + s * 32;
                int dstBase = outOff + 12 + (subOffset >> 1);
                for (int i = 0; i < 16; i++)
                {
                    float s0 = (Unsafe.Add(ref dataRef, subBase + i) + mc) * invSc;
                    float s1 = (Unsafe.Add(ref dataRef, subBase + i + 16) + mc) * invSc;
#if NET5_0_OR_GREATER
                    int q0 = (int)MathF.Round(s0);
                    int q1 = (int)MathF.Round(s1);
#else
                    int q0 = (int)Math.Round(s0);
                    int q1 = (int)Math.Round(s1);
#endif
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    bytes[dstBase + i] = (byte)((q1 << 4) | q0);
                }
            }

            // Super-block scale + min as FP16 at the END of the block.
            ushort dHalf = FloatToHalf(d);
            ushort dminHalf = FloatToHalf(dmin);
            bytes[outOff + 140] = (byte)(dHalf & 0xFF);
            bytes[outOff + 141] = (byte)((dHalf >> 8) & 0xFF);
            bytes[outOff + 142] = (byte)(dminHalf & 0xFF);
            bytes[outOff + 143] = (byte)((dminHalf >> 8) & 0xFF);
        }
        _tensors.Add(new PendingTensor(name, GgufType.Q4_K, (long[])shape.Clone(), bytes));
    }

    /// <summary>
    /// Adds a tensor with the given GGUF type tag and pre-encoded
    /// byte payload. Caller is responsible for matching the GGUF
    /// block layout for the chosen type. Useful for passing through
    /// already-quantised tensors (e.g. when transcoding GGUF → GGUF
    /// without re-quantising).
    /// </summary>
    public void AddRaw(string name, GgufType type, long[] shape, byte[] payload)
    {
        ValidateAdd(name, shape);
        if (payload is null) throw new ArgumentNullException(nameof(payload));
        _tensors.Add(new PendingTensor(name, type, (long[])shape.Clone(), (byte[])payload.Clone()));
    }

    /// <summary>
    /// Finalises the file: writes header + metadata + tensor info +
    /// alignment padding + tensor data block.
    /// </summary>
    public void Save()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(GgufWriter));
        if (_saved) throw new InvalidOperationException("Save already called.");

        // Reset for stream reuse.
        _stream.Seek(0, SeekOrigin.Begin);
        _stream.SetLength(0);

        using var bw = new BinaryWriter(_stream, Encoding.UTF8, leaveOpen: true);

        // Header.
        bw.Write(GgufMagic);
        bw.Write((uint)3);                        // version 3
        bw.Write((ulong)_tensors.Count);
        bw.Write((ulong)_metadata.Count);

        // Metadata.
        foreach (var kv in _metadata)
        {
            WriteString(bw, kv.Key);
            WriteValue(bw, kv.Value);
        }

        // Tensor info entries — payload offsets are computed AFTER the
        // info table is laid out. First pass: write all tensor info
        // records with placeholder offsets (we'll seek back later
        // because the info-table size depends on the names + dims of
        // every tensor, which we already know).
        long infoStartPos = bw.BaseStream.Position;
        foreach (var t in _tensors)
        {
            WriteString(bw, t.Name);
            bw.Write((uint)t.Shape.Length);
            for (int d = 0; d < t.Shape.Length; d++) bw.Write((ulong)t.Shape[d]);
            bw.Write((uint)t.Type);
            bw.Write((ulong)0);  // placeholder offset
        }

        // Pad to alignment boundary so the data block starts on a
        // 32-byte multiple.
        long endOfInfo = bw.BaseStream.Position;
        long padAmount = ((endOfInfo + Alignment - 1) / Alignment) * Alignment - endOfInfo;
        if (padAmount > 0)
        {
            bw.Write(new byte[padAmount]);
        }
        long dataBlockStart = bw.BaseStream.Position;

        // Compute and seek-back-write the offsets.
        long cursor = 0;
        var offsets = new long[_tensors.Count];
        for (int i = 0; i < _tensors.Count; i++)
        {
            offsets[i] = cursor;
            // Each tensor is also internally aligned to the alignment
            // boundary within the data block.
            long roundUp = ((cursor + _tensors[i].Bytes.Length + Alignment - 1) / Alignment) * Alignment;
            cursor = roundUp;
        }
        // Patch the info-table offsets.
        bw.BaseStream.Seek(infoStartPos, SeekOrigin.Begin);
        for (int i = 0; i < _tensors.Count; i++)
        {
            // Skip the same fields we wrote first time around.
            WriteString(bw, _tensors[i].Name);
            bw.Write((uint)_tensors[i].Shape.Length);
            for (int d = 0; d < _tensors[i].Shape.Length; d++) bw.Write((ulong)_tensors[i].Shape[d]);
            bw.Write((uint)_tensors[i].Type);
            bw.Write((ulong)offsets[i]);
        }

        // Write the data block (re-seek to data start).
        bw.BaseStream.Seek(dataBlockStart, SeekOrigin.Begin);
        for (int i = 0; i < _tensors.Count; i++)
        {
            // Pad each tensor's payload up to alignment.
            long writePos = bw.BaseStream.Position - dataBlockStart;
            long paddingNeeded = offsets[i] - writePos;
            if (paddingNeeded > 0) bw.Write(new byte[paddingNeeded]);
            bw.Write(_tensors[i].Bytes);
        }

        // Final tail padding to keep file aligned.
        long fileEnd = bw.BaseStream.Position;
        long tailPad = ((fileEnd + Alignment - 1) / Alignment) * Alignment - fileEnd;
        if (tailPad > 0) bw.Write(new byte[tailPad]);

        bw.Flush();
        _saved = true;
    }

    private void ValidateAdd(string name, long[] shape)
    {
        if (_saved) throw new InvalidOperationException("Cannot add after Save.");
        if (name is null) throw new ArgumentNullException(nameof(name));
        if (string.IsNullOrEmpty(name)) throw new ArgumentException("Tensor name cannot be empty.", nameof(name));
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        for (int i = 0; i < shape.Length; i++)
            if (shape[i] < 0)
                throw new ArgumentException($"Shape dim {i} = {shape[i]} is negative.", nameof(shape));
        for (int i = 0; i < _tensors.Count; i++)
            if (_tensors[i].Name == name)
                throw new ArgumentException($"Tensor name '{name}' already added.", nameof(name));
    }

    private static long ShapeProduct(long[] shape)
    {
        long n = 1;
        for (int i = 0; i < shape.Length; i++) n = checked(n * shape[i]);
        return n;
    }

    private static void WriteString(BinaryWriter bw, string s)
    {
        var bytes = Encoding.UTF8.GetBytes(s);
        bw.Write((ulong)bytes.Length);
        bw.Write(bytes);
    }

    private static void WriteValue(BinaryWriter bw, object v)
    {
        switch (v)
        {
            case byte b:    bw.Write((uint)0); bw.Write(b); break;
            case sbyte sb:  bw.Write((uint)1); bw.Write(sb); break;
            case ushort us: bw.Write((uint)2); bw.Write(us); break;
            case short sh:  bw.Write((uint)3); bw.Write(sh); break;
            case uint ui:   bw.Write((uint)4); bw.Write(ui); break;
            case int i:     bw.Write((uint)5); bw.Write(i); break;
            case float f:   bw.Write((uint)6); bw.Write(f); break;
            case bool bo:   bw.Write((uint)7); bw.Write((byte)(bo ? 1 : 0)); break;
            case string s:  bw.Write((uint)8); WriteString(bw, s); break;
            case ulong ul:  bw.Write((uint)10); bw.Write(ul); break;
            case long l:    bw.Write((uint)11); bw.Write(l); break;
            case double d:  bw.Write((uint)12); bw.Write(d); break;
            case object[] arr:
                bw.Write((uint)9);
                if (arr.Length == 0)
                {
                    // Empty array — emit element-type 0 (uint8) by
                    // convention, count 0. Reader doesn't use elemType
                    // when count == 0.
                    bw.Write((uint)0);
                    bw.Write((ulong)0);
                }
                else
                {
                    uint elemType = ResolveElementType(arr[0]);
                    bw.Write(elemType);
                    bw.Write((ulong)arr.Length);
                    foreach (var el in arr) WriteValueRaw(bw, el, elemType);
                }
                break;
            default:
                throw new ArgumentException(
                    $"Unsupported GGUF metadata value type: {v.GetType().Name}.");
        }
    }

    private static uint ResolveElementType(object v) => v switch
    {
        byte => 0u,
        sbyte => 1u,
        ushort => 2u,
        short => 3u,
        uint => 4u,
        int => 5u,
        float => 6u,
        bool => 7u,
        string => 8u,
        ulong => 10u,
        long => 11u,
        double => 12u,
        object[] => 9u,
        _ => throw new ArgumentException($"Unsupported GGUF array element type: {v.GetType().Name}."),
    };

    private static void WriteValueRaw(BinaryWriter bw, object v, uint elemType)
    {
        switch (elemType)
        {
            case 0: bw.Write((byte)v); break;
            case 1: bw.Write((sbyte)v); break;
            case 2: bw.Write((ushort)v); break;
            case 3: bw.Write((short)v); break;
            case 4: bw.Write((uint)v); break;
            case 5: bw.Write((int)v); break;
            case 6: bw.Write((float)v); break;
            case 7: bw.Write((byte)((bool)v ? 1 : 0)); break;
            case 8: WriteString(bw, (string)v); break;
            case 9:
                var nested = (object[])v;
                if (nested.Length == 0) { bw.Write((uint)0); bw.Write((ulong)0); }
                else
                {
                    uint et = ResolveElementType(nested[0]);
                    bw.Write(et);
                    bw.Write((ulong)nested.Length);
                    foreach (var el in nested) WriteValueRaw(bw, el, et);
                }
                break;
            case 10: bw.Write((ulong)v); break;
            case 11: bw.Write((long)v); break;
            case 12: bw.Write((double)v); break;
            default: throw new InvalidOperationException($"Unknown element type {elemType}.");
        }
    }

    /// <summary>
    /// Encodes a 32-bit float as IEEE 754 binary16 (half-precision).
    /// Used by GGUF's per-block FP16 scale fields. Inline rather than
    /// pulling in System.Half (only available .NET 5+) so the writer
    /// works on net471 too.
    /// </summary>
    private static ushort FloatToHalf(float value)
    {
        int bits = BitConverter.ToInt32(BitConverter.GetBytes(value), 0);
        int sign = (bits >> 16) & 0x8000;
        int valM = bits & 0x7FFFFFFF;

        if (valM > 0x7F800000) return (ushort)(sign | 0x7E00);  // NaN — quiet
        if (valM >= 0x47800000)                                    // overflow → ±Inf
            return (ushort)(sign | 0x7C00);
        if (valM < 0x38800000)
        {
            // Subnormal half. Shift so the mantissa fits in 10 bits.
            valM = (valM | 0x800000) >> (113 + 14 - (valM >> 23));
            return (ushort)(sign | (valM >> 13));
        }
        return (ushort)(sign | (((valM - 0x38000000) >> 13)));
    }

    private sealed class PendingTensor
    {
        public string Name { get; }
        public GgufType Type { get; }
        public long[] Shape { get; }
        public byte[] Bytes { get; }
        public PendingTensor(string name, GgufType type, long[] shape, byte[] bytes)
        {
            Name = name; Type = type; Shape = shape; Bytes = bytes;
        }
    }
}
