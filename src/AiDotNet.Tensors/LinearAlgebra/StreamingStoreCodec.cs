// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.IO;
using System.IO.Compression;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Encodes/decodes weight buffers to bf16 for the streaming pool's backing store
/// (2x smaller disk + resident bytes at ~0.17% RMS error). bf16 keeps the full
/// 8-bit fp32 exponent + 7 mantissa bits, so the dynamic range is identical to
/// fp32 and only low-order precision is lost.
///
/// <para>Two rounding modes: round-to-nearest-even (deterministic, for inference
/// where the quantization happens once) and STOCHASTIC (unbiased — round up with
/// probability equal to the dropped fraction, so accumulating many bf16 stores
/// during training doesn't bias the weights, the standard fix for bf16 masters).</para>
/// </summary>
internal static class StreamingStoreCodec
{
    /// <summary>bf16 element size in bytes (stored little-endian).</summary>
    internal const int Bf16ElementSize = 2;

    // Lossless payload framing: one leading tag byte, then the body. These are WIRE FORMAT - a
    // stored buffer written by an older build is decoded by these same values, so they may not
    // change meaning.
    /// <summary>Tag: body is the byte-plane-shuffled bytes, stored uncompressed.</summary>
    private const byte RawShuffledTag = 0;
    /// <summary>Tag: body is the Deflate-compressed byte-plane-shuffled bytes.</summary>
    private const byte DeflateCompressedTag = 1;
    /// <summary>Length of the leading tag byte.</summary>
    private const int LosslessTagLength = sizeof(byte);

    // Fast, non-crypto per-thread PRNG for stochastic rounding. Stochastic
    // rounding is a NUMERICAL technique (PyTorch/CUDA use Philox counters) — it
    // needs a cheap high-rate source, not cryptographic randomness, so a
    // thread-static xorshift is correct here. Seeded off the managed thread id so
    // threads diverge; never used for security.
    [ThreadStatic] private static ulong _rngState;

    private static uint NextRand16()
    {
        ulong x = _rngState;
        if (x == 0) x = ((ulong)System.Threading.Thread.CurrentThread.ManagedThreadId * 0x9E3779B97F4A7C15UL) | 1UL;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        _rngState = x;
        return (uint)(x >> 48) & 0xFFFFu; // top 16 bits → uniform [0, 0xFFFF]
    }

    /// <summary>
    /// Pins the per-thread stochastic-rounding PRNG to a fixed seed for the CURRENT thread.
    /// Production never calls this — the stream auto-seeds from the managed thread id and stochastic
    /// rounding is unbiased either way. It exists so convergence tests can make the rounding sequence
    /// reproducible instead of depending on which pool thread xUnit scheduled them on (and on RNG
    /// state left by earlier tests on that thread) — the source of intermittent failures.
    /// </summary>
    internal static void SeedStochasticRng(ulong seed) => _rngState = seed | 1UL;

    private static unsafe uint F32Bits(float v) => *(uint*)&v;
    private static unsafe float BitsF32(uint b) => *(float*)&b;

    private static ushort EncodeOne(float value, bool stochastic)
    {
        uint bits = F32Bits(value);
        // Non-finite (Inf / NaN): take the top 16 bits directly; force the bf16
        // quiet-NaN bit so a NaN stays a NaN through the round-trip.
        if ((bits & 0x7F800000u) == 0x7F800000u)
        {
            ushort hi = (ushort)(bits >> 16);
            if ((bits & 0x007FFFFFu) != 0) hi |= 0x0040; // quiet NaN
            return hi;
        }
        uint rounded;
        if (stochastic)
        {
            // Round up iff the dropped low-16 fraction + a uniform [0,2^16) draw
            // carries into bit 16. P(round up) = low16 / 2^16 → unbiased.
            rounded = (bits + NextRand16()) >> 16;
        }
        else
        {
            // Round-to-nearest-even: bias 0x7FFF + LSB-of-target, then truncate.
            uint lsb = (bits >> 16) & 1u;
            rounded = (bits + 0x7FFFu + lsb) >> 16;
        }
        return (ushort)rounded;
    }

    /// <summary>fp32 → bf16 little-endian bytes. <paramref name="dst"/> must be
    /// <c>src.Length * 2</c> bytes.</summary>
    internal static void EncodeFloat(ReadOnlySpan<float> src, Span<byte> dst, bool stochastic)
    {
        int n = src.Length;
        int i = 0;
#if NET8_0_OR_GREATER
        if (!stochastic && Avx2.IsSupported && n >= 8)
        {
            unsafe
            {
                fixed (float* pSrc = src)
                fixed (byte* pDst = dst)
                {
                    var vExpMask = Vector256.Create(0x7F800000u);
                    var vOne = Vector256.Create(1u);
                    var vBias = Vector256.Create(0x7FFFu);
                    int limit = n & ~7;
                    for (; i < limit; i += 8)
                    {
                        var vf = Avx.LoadVector256(pSrc + i);
                        var bits = vf.AsUInt32();
                        var isNonFinite = Avx2.CompareEqual(Avx2.And(bits, vExpMask), vExpMask);
                        if (Avx.MoveMask(isNonFinite.AsSingle()) != 0)
                        {
                            for (int k = 0; k < 8; k++)
                            {
                                ushort raw = EncodeOne(pSrc[i + k], false);
                                pDst[(i + k) * 2] = (byte)(raw & 0xFF);
                                pDst[(i + k) * 2 + 1] = (byte)(raw >> 8);
                            }
                            continue;
                        }
                        var lsb = Avx2.And(Avx2.ShiftRightLogical(bits, 16), vOne);
                        var rounded = Avx2.ShiftRightLogical(Avx2.Add(Avx2.Add(bits, vBias), lsb), 16);
                        // Pack 8 uint32 (each in [0, 65535]) into 8 uint16 in lower 128 bits.
                        var lo128 = rounded.GetLower().AsInt32();
                        var hi128 = rounded.GetUpper().AsInt32();
                        var packed = Sse41.PackUnsignedSaturate(lo128, hi128);
                        Sse2.Store((ushort*)(pDst + i * 2), packed);
                    }
                }
            }
        }
#endif
        for (; i < n; i++)
        {
            ushort raw = EncodeOne(src[i], stochastic);
            dst[i * 2] = (byte)(raw & 0xFF);
            dst[i * 2 + 1] = (byte)((raw >> 8) & 0xFF);
        }
    }

    /// <summary>fp64 → bf16 little-endian bytes (via fp32). <paramref name="dst"/>
    /// must be <c>src.Length * 2</c> bytes.</summary>
    internal static void EncodeDouble(ReadOnlySpan<double> src, Span<byte> dst, bool stochastic)
    {
        for (int i = 0; i < src.Length; i++)
        {
            ushort raw = EncodeOne((float)src[i], stochastic);
            dst[i * 2] = (byte)(raw & 0xFF);
            dst[i * 2 + 1] = (byte)((raw >> 8) & 0xFF);
        }
    }

    /// <summary>bf16 little-endian bytes → fp32. <paramref name="src"/> is
    /// <c>dst.Length * 2</c> bytes.</summary>
    internal static void DecodeFloat(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int n = dst.Length;
        int i = 0;
#if NET8_0_OR_GREATER
        if (Avx2.IsSupported && n >= 8)
        {
            unsafe
            {
                fixed (byte* pSrc = src)
                fixed (float* pDst = dst)
                {
                    int limit = n & ~7;
                    for (; i < limit; i += 8)
                    {
                        var bf16 = Sse2.LoadVector128((ushort*)(pSrc + i * 2));
                        var u32 = Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(bf16).AsUInt32(), 16);
                        Avx.Store(pDst + i, u32.AsSingle());
                    }
                }
            }
        }
#endif
        for (; i < n; i++)
        {
            uint raw = (uint)(src[i * 2] | (src[i * 2 + 1] << 8));
            dst[i] = BitsF32(raw << 16);
        }
    }

    /// <summary>bf16 little-endian bytes → fp64. <paramref name="src"/> is
    /// <c>dst.Length * 2</c> bytes.</summary>
    internal static void DecodeDouble(ReadOnlySpan<byte> src, Span<double> dst)
    {
        for (int i = 0; i < dst.Length; i++)
        {
            uint raw = (uint)(src[i * 2] | (src[i * 2 + 1] << 8));
            dst[i] = BitsF32(raw << 16);
        }
    }

    // ── int8 PER-ROW symmetric quantization (4x vs fp32) ──────────────────────
    // Layout: [int32 rows][rows × fp32 scale][count × signed int8]. One scale per ROW
    // (output channel) — each row uses its own max, so a small-magnitude row isn't
    // clipped by a global max one large row dominates. That preserves much more SNR than
    // a single per-tensor scale on trained weights whose row magnitudes vary widely (the
    // common transformer case), and it's the layout SgemmWithInt8RowScaledCachedB consumes
    // directly (sbyte[n,k] + per-row scales) so the quantized weight can feed the int8 GEMM
    // with NO upcast. `rows` = the weight's leading dim (output channels); k = count/rows.
    // ~1.1% per-tensor RMSE drops to noticeably less per-row; still opt-in (never Auto).

    /// <summary>int8 header bytes (4-byte row count + one 4-byte fp32 scale per row).</summary>
    internal static int Int8HeaderBytes(int rows) => 4 + 4 * rows;
    /// <summary>int8 buffer size for <paramref name="count"/> elements in
    /// <paramref name="rows"/> rows: header + 1 byte/element.</summary>
    internal static int Int8BufferBytes(int count, int rows) => Int8HeaderBytes(rows) + count;

    private static void WriteInt32(Span<byte> dst, int off, int v)
    {
        dst[off] = (byte)v; dst[off + 1] = (byte)(v >> 8); dst[off + 2] = (byte)(v >> 16); dst[off + 3] = (byte)(v >> 24);
    }
    private static int ReadInt32(ReadOnlySpan<byte> src, int off)
        => src[off] | (src[off + 1] << 8) | (src[off + 2] << 16) | (src[off + 3] << 24);
    private static void WriteScaleAt(Span<byte> dst, int off, float scale)
    {
        uint sb = F32Bits(scale);
        dst[off] = (byte)sb; dst[off + 1] = (byte)(sb >> 8); dst[off + 2] = (byte)(sb >> 16); dst[off + 3] = (byte)(sb >> 24);
    }
    private static float ReadScaleAt(ReadOnlySpan<byte> src, int off)
        => BitsF32((uint)(src[off] | (src[off + 1] << 8) | (src[off + 2] << 16) | (src[off + 3] << 24)));

    private static byte QuantOne(double v, double inv)
    {
        int q = (int)Math.Round(v * inv);
        if (q > 127) q = 127; else if (q < -127) q = -127; // symmetric, avoid -128
        return (byte)(sbyte)q;
    }

    /// <summary>fp32 → per-row int8. <paramref name="dst"/> must be
    /// <c>Int8BufferBytes(src.Length, rows)</c>; <paramref name="rows"/> must divide the length.</summary>
    internal static void EncodeInt8Float(ReadOnlySpan<float> src, Span<byte> dst, int rows)
    {
        int count = src.Length;
        if (rows <= 0 || count % rows != 0)
            throw new ArgumentException($"int8 encode: rows ({rows}) must be > 0 and divide length ({count}).", nameof(rows));
        int k = count / rows;
        int dataOff = Int8HeaderBytes(rows);
        WriteInt32(dst, 0, rows);
        for (int r = 0; r < rows; r++)
        {
            int baseI = r * k;
            float amax = 0f;
            for (int j = 0; j < k; j++)
            {
                float v = src[baseI + j];
                // Reject NaN/Infinity at the boundary: a poisoned amax → 1/scale = ±Inf →
                // (int)Math.Round(±Inf) = an architecture-dependent sentinel. Fail fast.
                if (float.IsNaN(v) || float.IsInfinity(v))
                    throw new ArgumentException(
                        $"int8 streaming-store encoder cannot encode non-finite value at index {baseI + j} (got {v}).",
                        nameof(src));
                float a = Math.Abs(v); if (a > amax) amax = a;
            }
            float scale = amax > 0f ? amax / 127f : 1f;
            WriteScaleAt(dst, 4 + r * 4, scale);
            double inv = 1.0 / scale;
            for (int j = 0; j < k; j++) dst[dataOff + baseI + j] = QuantOne(src[baseI + j], inv);
        }
    }

    /// <summary>fp64 → per-row int8.</summary>
    internal static void EncodeInt8Double(ReadOnlySpan<double> src, Span<byte> dst, int rows)
    {
        int count = src.Length;
        if (rows <= 0 || count % rows != 0)
            throw new ArgumentException($"int8 encode: rows ({rows}) must be > 0 and divide length ({count}).", nameof(rows));
        int k = count / rows;
        int dataOff = Int8HeaderBytes(rows);
        WriteInt32(dst, 0, rows);
        for (int r = 0; r < rows; r++)
        {
            int baseI = r * k;
            double amax = 0.0;
            for (int j = 0; j < k; j++)
            {
                double v = src[baseI + j];
                if (double.IsNaN(v) || double.IsInfinity(v))
                    throw new ArgumentException(
                        $"int8 streaming-store encoder cannot encode non-finite value at index {baseI + j} (got {v}).",
                        nameof(src));
                double a = Math.Abs(v); if (a > amax) amax = a;
            }
            float scale = amax > 0.0 ? (float)(amax / 127.0) : 1f;
            WriteScaleAt(dst, 4 + r * 4, scale);
            double inv = 1.0 / scale;
            for (int j = 0; j < k; j++) dst[dataOff + baseI + j] = QuantOne(src[baseI + j], inv);
        }
    }

    /// <summary>
    /// Fused transpose + per-output-row int8 encoding for a logical Linear weight
    /// <c>[sourceRows, sourceColumns]</c>. Writes the kernel-ready <c>[sourceColumns, sourceRows]</c>
    /// layout directly, avoiding a full-size transposed fp32 temporary. Output rows are independent
    /// and are quantized in parallel for paper-scale weights.
    /// </summary>
    internal static void EncodeInt8TransposedFloat(
        ReadOnlyMemory<float> src, byte[] dst, int sourceRows, int sourceColumns)
    {
        if (sourceRows <= 0 || sourceColumns <= 0 || (long)sourceRows * sourceColumns != src.Length)
            throw new ArgumentException("int8 transposed encode dimensions must match src.Length.", nameof(src));
        int dataOff = Int8HeaderBytes(sourceColumns);
        WriteInt32(dst, 0, sourceColumns);

        // One-output-column tasks walk src with a sourceColumns-sized stride. On a [4096,16384]
        // projection that fetches a separate cache line for every scalar and made first-use encoding
        // take tens of seconds. Work in cache-line-aligned column tiles instead: each source row is
        // consumed contiguously while only a small set of destination cache lines stays hot.
        const int columnBlock = 64;
        int blockCount = (sourceColumns + columnBlock - 1) / columnBlock;
        Helpers.CpuParallelSettings.LightweightParallel(blockCount, src.Length, block =>
        {
            var values = src.Span;
            int columnStart = block * columnBlock;
            int width = Math.Min(columnBlock, sourceColumns - columnStart);
            var maxima = new float[width];

            for (int inputRow = 0; inputRow < sourceRows; inputRow++)
            {
                int sourceBase = inputRow * sourceColumns + columnStart;
                for (int column = 0; column < width; column++)
                {
                    int sourceIndex = sourceBase + column;
                    float value = values[sourceIndex];
                    if (float.IsNaN(value) || float.IsInfinity(value))
                        throw new ArgumentException(
                            $"int8 streaming-store encoder cannot encode non-finite value at index {sourceIndex} (got {value}).",
                            nameof(src));
                    float magnitude = Math.Abs(value);
                    if (magnitude > maxima[column]) maxima[column] = magnitude;
                }
            }

            var inverses = new double[width];
            for (int column = 0; column < width; column++)
            {
                float scale = maxima[column] > 0f ? maxima[column] / 127f : 1f;
                WriteScaleAt(dst, 4 + (columnStart + column) * 4, scale);
                inverses[column] = 1.0 / scale;
            }

            for (int inputRow = 0; inputRow < sourceRows; inputRow++)
            {
                int sourceBase = inputRow * sourceColumns + columnStart;
                for (int column = 0; column < width; column++)
                {
                    int outputRow = columnStart + column;
                    dst[dataOff + outputRow * sourceRows + inputRow]
                        = QuantOne(values[sourceBase + column], inverses[column]);
                }
            }
        });
    }

    /// <summary>fp64 counterpart of <see cref="EncodeInt8TransposedFloat"/>.</summary>
    internal static void EncodeInt8TransposedDouble(
        ReadOnlyMemory<double> src, byte[] dst, int sourceRows, int sourceColumns)
    {
        if (sourceRows <= 0 || sourceColumns <= 0 || (long)sourceRows * sourceColumns != src.Length)
            throw new ArgumentException("int8 transposed encode dimensions must match src.Length.", nameof(src));
        int dataOff = Int8HeaderBytes(sourceColumns);
        WriteInt32(dst, 0, sourceColumns);

        const int columnBlock = 64;
        int blockCount = (sourceColumns + columnBlock - 1) / columnBlock;
        Helpers.CpuParallelSettings.LightweightParallel(blockCount, src.Length, block =>
        {
            var values = src.Span;
            int columnStart = block * columnBlock;
            int width = Math.Min(columnBlock, sourceColumns - columnStart);
            var maxima = new double[width];

            for (int inputRow = 0; inputRow < sourceRows; inputRow++)
            {
                int sourceBase = inputRow * sourceColumns + columnStart;
                for (int column = 0; column < width; column++)
                {
                    int sourceIndex = sourceBase + column;
                    double value = values[sourceIndex];
                    if (double.IsNaN(value) || double.IsInfinity(value))
                        throw new ArgumentException(
                            $"int8 streaming-store encoder cannot encode non-finite value at index {sourceIndex} (got {value}).",
                            nameof(src));
                    double magnitude = Math.Abs(value);
                    if (magnitude > maxima[column]) maxima[column] = magnitude;
                }
            }

            var inverses = new double[width];
            for (int column = 0; column < width; column++)
            {
                float scale = maxima[column] > 0.0 ? (float)(maxima[column] / 127.0) : 1f;
                WriteScaleAt(dst, 4 + (columnStart + column) * 4, scale);
                inverses[column] = 1.0 / scale;
            }

            for (int inputRow = 0; inputRow < sourceRows; inputRow++)
            {
                int sourceBase = inputRow * sourceColumns + columnStart;
                for (int column = 0; column < width; column++)
                {
                    int outputRow = columnStart + column;
                    dst[dataOff + outputRow * sourceRows + inputRow]
                        = QuantOne(values[sourceBase + column], inverses[column]);
                }
            }
        });
    }

    /// <summary>per-row int8 → fp32 (dequant fallback). <paramref name="src"/> is the encoded buffer.</summary>
    internal static void DecodeInt8Float(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int rows = ReadInt32(src, 0);
        int count = dst.Length;
        int k = count / rows;
        int dataOff = Int8HeaderBytes(rows);
#if NET8_0_OR_GREATER
        if (Avx2.IsSupported && k >= 16)
        {
            unsafe
            {
                fixed (byte* pSrc = src)
                fixed (float* pDst = dst)
                {
                    sbyte* pData = (sbyte*)(pSrc + dataOff);
                    int limit16 = k & ~15;
                    for (int r = 0; r < rows; r++)
                    {
                        float scale = ReadScaleAt(src, 4 + r * 4);
                        var vScale = Vector256.Create(scale);
                        int baseI = r * k;
                        int j = 0;
                        for (; j < limit16; j += 16)
                        {
                            var b16 = Sse2.LoadVector128(pData + baseI + j);
                            var lo = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(b16));
                            var hi = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(b16, 8)));
                            Avx.Store(pDst + baseI + j, Avx.Multiply(lo, vScale));
                            Avx.Store(pDst + baseI + j + 8, Avx.Multiply(hi, vScale));
                        }
                        for (; j < k; j++) pDst[baseI + j] = pData[baseI + j] * scale;
                    }
                }
            }
            return;
        }
#endif
        for (int r = 0; r < rows; r++)
        {
            float scale = ReadScaleAt(src, 4 + r * 4);
            int baseI = r * k;
            for (int j = 0; j < k; j++) dst[baseI + j] = (sbyte)src[dataOff + baseI + j] * scale;
        }
    }

    /// <summary>per-row int8 → fp64.</summary>
    internal static void DecodeInt8Double(ReadOnlySpan<byte> src, Span<double> dst)
    {
        int rows = ReadInt32(src, 0);
        int count = dst.Length;
        int k = count / rows;
        int dataOff = Int8HeaderBytes(rows);
        for (int r = 0; r < rows; r++)
        {
            float scale = ReadScaleAt(src, 4 + r * 4);
            int baseI = r * k;
            for (int j = 0; j < k; j++) dst[baseI + j] = (sbyte)src[dataOff + baseI + j] * (double)scale;
        }
    }

    // ── Compute-path extraction: pull the int8 weight + per-row scales out of the encoded
    //    buffer WITHOUT dequantizing, so a streaming int8 weight can feed the int8 GEMM directly.
    /// <summary>Row count stored in an int8 buffer header.</summary>
    internal static int Int8RowsOf(ReadOnlySpan<byte> src) => ReadInt32(src, 0);
    /// <summary>Per-row scales from an int8 buffer.</summary>
    internal static float[] Int8ScalesOf(ReadOnlySpan<byte> src)
    {
        int rows = ReadInt32(src, 0);
        var s = new float[rows];
        for (int r = 0; r < rows; r++) s[r] = ReadScaleAt(src, 4 + r * 4);
        return s;
    }
    /// <summary>The <paramref name="count"/> signed int8 weights from an int8 buffer (row-major [rows,k]).</summary>
    internal static sbyte[] Int8DataOf(ReadOnlySpan<byte> src, int count)
    {
        int rows = ReadInt32(src, 0);
        int dataOff = Int8HeaderBytes(rows);
        var d = new sbyte[count];
        for (int i = 0; i < count; i++) d[i] = (sbyte)src[dataOff + i];
        return d;
    }

    // ── int4 GROUP symmetric quantization (8x vs fp32) ───────────────────────
    // Layout: [int32 count][int32 groupSize][numGroups × fp32 scale][ceil(count/2) packed nibbles].
    // AWQ/GPTQ-style group quantization: contiguous runs of `groupSize` elements share one
    // symmetric scale (amax/7). 4 bits/weight = 8x compression vs fp32 — the most aggressive
    // rung of the quant ladder, required to make the very largest (>~20B) models RESIDENT in a
    // 16 GiB budget. Group (not per-tensor) scaling keeps the int4 RMSE bounded despite the tiny
    // 4-bit range; smaller groups = better SNR at a small header cost (one fp32 per group).
    // Signed 4-bit range is [-7, 7] (8 is excluded to stay symmetric, mirroring int8's -127).
    // Each byte packs two elements: low nibble = even index, high nibble = odd index.
    // Explicit opt-in only — Auto never picks int4 (far lossier than bf16/int8).

    /// <summary>Default int4 group size (AWQ/GPTQ convention). One fp32 scale per 128 weights.</summary>
    internal const int DefaultInt4GroupSize = 128;

    /// <summary>Number of int4 groups covering <paramref name="count"/> elements at
    /// <paramref name="groupSize"/> (the last group may be partial).</summary>
    internal static int Int4NumGroups(int count, int groupSize) => (count + groupSize - 1) / groupSize;

    /// <summary>int4 header bytes: 4 (count) + 4 (groupSize) + one 4-byte fp32 scale per group.</summary>
    internal static int Int4HeaderBytes(int numGroups) => 8 + 4 * numGroups;

    /// <summary>int4 buffer size for <paramref name="count"/> elements at <paramref name="groupSize"/>:
    /// header + ceil(count/2) packed-nibble bytes.</summary>
    internal static int Int4BufferBytes(int count, int groupSize)
        => Int4HeaderBytes(Int4NumGroups(count, groupSize)) + (count + 1) / 2;

    private static sbyte QuantOneInt4(double v, double inv)
    {
        int q = (int)Math.Round(v * inv);
        if (q > 7) q = 7; else if (q < -7) q = -7; // symmetric, avoid -8
        return (sbyte)q;
    }

    // Write a signed 4-bit value into the low (even i) or high (odd i) nibble of dst[dataOff + i/2].
    private static void PackNibble(Span<byte> dst, int dataOff, int i, sbyte q)
    {
        int b = dataOff + (i >> 1);
        byte nib = (byte)(q & 0x0F);
        if ((i & 1) == 0) dst[b] = (byte)((dst[b] & 0xF0) | nib);
        else dst[b] = (byte)((dst[b] & 0x0F) | (nib << 4));
    }

    // Read + sign-extend the 4-bit value at element index i.
    private static int UnpackNibble(ReadOnlySpan<byte> src, int dataOff, int i)
    {
        byte by = src[dataOff + (i >> 1)];
        int n = (i & 1) == 0 ? (by & 0x0F) : (by >> 4) & 0x0F;
        return (n & 0x8) != 0 ? n - 16 : n; // sign-extend -8..7
    }

    /// <summary>fp32 → int4 group-quant. <paramref name="dst"/> must be
    /// <c>Int4BufferBytes(src.Length, groupSize)</c>.</summary>
    internal static void EncodeInt4Float(ReadOnlySpan<float> src, Span<byte> dst, int groupSize)
    {
        int count = src.Length;
        if (groupSize <= 0)
            throw new ArgumentException($"int4 encode: groupSize ({groupSize}) must be > 0.", nameof(groupSize));
        int numGroups = Int4NumGroups(count, groupSize);
        int dataOff = Int4HeaderBytes(numGroups);
        WriteInt32(dst, 0, count);
        WriteInt32(dst, 4, groupSize);
        for (int g = 0; g < numGroups; g++)
        {
            int baseI = g * groupSize;
            int len = Math.Min(groupSize, count - baseI);
            float amax = 0f;
            for (int j = 0; j < len; j++)
            {
                float v = src[baseI + j];
                if (float.IsNaN(v) || float.IsInfinity(v))
                    throw new ArgumentException(
                        $"int4 streaming-store encoder cannot encode non-finite value at index {baseI + j} (got {v}).",
                        nameof(src));
                float a = Math.Abs(v); if (a > amax) amax = a;
            }
            float scale = amax > 0f ? amax / 7f : 1f;
            WriteScaleAt(dst, 8 + g * 4, scale);
            double inv = 1.0 / scale;
            for (int j = 0; j < len; j++) PackNibble(dst, dataOff, baseI + j, QuantOneInt4(src[baseI + j], inv));
        }
    }

    /// <summary>fp64 → int4 group-quant.</summary>
    internal static void EncodeInt4Double(ReadOnlySpan<double> src, Span<byte> dst, int groupSize)
    {
        int count = src.Length;
        if (groupSize <= 0)
            throw new ArgumentException($"int4 encode: groupSize ({groupSize}) must be > 0.", nameof(groupSize));
        int numGroups = Int4NumGroups(count, groupSize);
        int dataOff = Int4HeaderBytes(numGroups);
        WriteInt32(dst, 0, count);
        WriteInt32(dst, 4, groupSize);
        for (int g = 0; g < numGroups; g++)
        {
            int baseI = g * groupSize;
            int len = Math.Min(groupSize, count - baseI);
            double amax = 0.0;
            for (int j = 0; j < len; j++)
            {
                double v = src[baseI + j];
                if (double.IsNaN(v) || double.IsInfinity(v))
                    throw new ArgumentException(
                        $"int4 streaming-store encoder cannot encode non-finite value at index {baseI + j} (got {v}).",
                        nameof(src));
                double a = Math.Abs(v); if (a > amax) amax = a;
            }
            float scale = amax > 0.0 ? (float)(amax / 7.0) : 1f;
            WriteScaleAt(dst, 8 + g * 4, scale);
            double inv = 1.0 / scale;
            for (int j = 0; j < len; j++) PackNibble(dst, dataOff, baseI + j, QuantOneInt4(src[baseI + j], inv));
        }
    }

    /// <summary>
    /// Fused transpose + int4 group encoding for a logical Linear weight
    /// <c>[sourceRows, sourceColumns]</c>. The encoded element at flat index <c>i</c> is read from
    /// the corresponding position in the transposed <c>[sourceColumns, sourceRows]</c> view, so no
    /// full-size floating-point transpose is allocated. Even-sized groups occupy disjoint packed
    /// bytes and can therefore be encoded independently in parallel.
    /// </summary>
    internal static void EncodeInt4TransposedFloat(
        ReadOnlyMemory<float> src, byte[] dst, int sourceRows, int sourceColumns, int groupSize)
    {
        if (sourceRows <= 0 || sourceColumns <= 0 || (long)sourceRows * sourceColumns != src.Length)
            throw new ArgumentException("int4 transposed encode dimensions must match src.Length.", nameof(src));
        if (groupSize <= 0)
            throw new ArgumentException($"int4 encode: groupSize ({groupSize}) must be > 0.", nameof(groupSize));

        int count = src.Length;
        int numGroups = Int4NumGroups(count, groupSize);
        int dataOff = Int4HeaderBytes(numGroups);
        WriteInt32(dst, 0, count);
        WriteInt32(dst, 4, groupSize);

        // The production Linear layout uses K divisible by the even default group size. Encode a
        // block of output columns together so each source-row read is contiguous and the packed
        // destination cache lines remain hot. This is byte-identical to materializing Wᵀ first.
        // THREAD-SAFETY INVARIANT: an even groupSize that divides sourceRows forces sourceRows to
        // be even, so every packed byte lies inside one transposed output row. Column tiles never
        // read-modify-write a shared nibble byte. Do not relax this guard for odd sourceRows
        // without serializing the packing pass.
        if ((groupSize & 1) == 0 && sourceRows % groupSize == 0)
        {
            const int columnBlock = 64;
            int blockCount = (sourceColumns + columnBlock - 1) / columnBlock;
            Helpers.CpuParallelSettings.LightweightParallel(blockCount, count, block =>
            {
                var values = src.Span;
                int columnStart = block * columnBlock;
                int width = Math.Min(columnBlock, sourceColumns - columnStart);
                var maxima = new float[width];
                var inverses = new double[width];

                for (int rowStart = 0; rowStart < sourceRows; rowStart += groupSize)
                {
                    Array.Clear(maxima, 0, width);
                    for (int inputRow = rowStart; inputRow < rowStart + groupSize; inputRow++)
                    {
                        int sourceBase = inputRow * sourceColumns + columnStart;
                        for (int column = 0; column < width; column++)
                        {
                            int sourceIndex = sourceBase + column;
                            float value = values[sourceIndex];
                            if (float.IsNaN(value) || float.IsInfinity(value))
                                throw new ArgumentException(
                                    $"int4 streaming-store encoder cannot encode non-finite value at index {sourceIndex} (got {value}).",
                                    nameof(src));
                            float magnitude = Math.Abs(value);
                            if (magnitude > maxima[column]) maxima[column] = magnitude;
                        }
                    }

                    for (int column = 0; column < width; column++)
                    {
                        float scale = maxima[column] > 0f ? maxima[column] / 7f : 1f;
                        int transposedIndex = (columnStart + column) * sourceRows + rowStart;
                        WriteScaleAt(dst, 8 + (transposedIndex / groupSize) * 4, scale);
                        inverses[column] = 1.0 / scale;
                    }

                    for (int inputRow = rowStart; inputRow < rowStart + groupSize; inputRow++)
                    {
                        int sourceBase = inputRow * sourceColumns + columnStart;
                        for (int column = 0; column < width; column++)
                        {
                            int transposedIndex = (columnStart + column) * sourceRows + inputRow;
                            PackNibble(dst, dataOff, transposedIndex,
                                QuantOneInt4(values[sourceBase + column], inverses[column]));
                        }
                    }
                }
            });
            return;
        }

        void EncodeGroup(int group)
        {
            var values = src.Span;
            int baseI = group * groupSize;
            int len = Math.Min(groupSize, count - baseI);
            float amax = 0f;
            for (int j = 0; j < len; j++)
            {
                int transposedIndex = baseI + j;
                int sourceIndex = (transposedIndex % sourceRows) * sourceColumns
                    + transposedIndex / sourceRows;
                float value = values[sourceIndex];
                if (float.IsNaN(value) || float.IsInfinity(value))
                    throw new ArgumentException(
                        $"int4 streaming-store encoder cannot encode non-finite value at index {sourceIndex} (got {value}).",
                        nameof(src));
                float magnitude = Math.Abs(value);
                if (magnitude > amax) amax = magnitude;
            }

            float scale = amax > 0f ? amax / 7f : 1f;
            WriteScaleAt(dst, 8 + group * 4, scale);
            double inv = 1.0 / scale;
            for (int j = 0; j < len; j++)
            {
                int transposedIndex = baseI + j;
                int sourceIndex = (transposedIndex % sourceRows) * sourceColumns
                    + transposedIndex / sourceRows;
                PackNibble(dst, dataOff, transposedIndex, QuantOneInt4(values[sourceIndex], inv));
            }
        }

        if ((groupSize & 1) == 0)
            Helpers.CpuParallelSettings.LightweightParallel(numGroups, count, EncodeGroup);
        else
            for (int group = 0; group < numGroups; group++) EncodeGroup(group);
    }

    /// <summary>fp64 counterpart of <see cref="EncodeInt4TransposedFloat"/>.</summary>
    internal static void EncodeInt4TransposedDouble(
        ReadOnlyMemory<double> src, byte[] dst, int sourceRows, int sourceColumns, int groupSize)
    {
        if (sourceRows <= 0 || sourceColumns <= 0 || (long)sourceRows * sourceColumns != src.Length)
            throw new ArgumentException("int4 transposed encode dimensions must match src.Length.", nameof(src));
        if (groupSize <= 0)
            throw new ArgumentException($"int4 encode: groupSize ({groupSize}) must be > 0.", nameof(groupSize));

        int count = src.Length;
        int numGroups = Int4NumGroups(count, groupSize);
        int dataOff = Int4HeaderBytes(numGroups);
        WriteInt32(dst, 0, count);
        WriteInt32(dst, 4, groupSize);

        // THREAD-SAFETY INVARIANT: an even groupSize that divides sourceRows forces sourceRows to
        // be even, so every packed byte lies inside one transposed output row. Column tiles never
        // read-modify-write a shared nibble byte. Do not relax this guard for odd sourceRows
        // without serializing the packing pass.
        if ((groupSize & 1) == 0 && sourceRows % groupSize == 0)
        {
            const int columnBlock = 64;
            int blockCount = (sourceColumns + columnBlock - 1) / columnBlock;
            Helpers.CpuParallelSettings.LightweightParallel(blockCount, count, block =>
            {
                var values = src.Span;
                int columnStart = block * columnBlock;
                int width = Math.Min(columnBlock, sourceColumns - columnStart);
                var maxima = new double[width];
                var inverses = new double[width];

                for (int rowStart = 0; rowStart < sourceRows; rowStart += groupSize)
                {
                    Array.Clear(maxima, 0, width);
                    for (int inputRow = rowStart; inputRow < rowStart + groupSize; inputRow++)
                    {
                        int sourceBase = inputRow * sourceColumns + columnStart;
                        for (int column = 0; column < width; column++)
                        {
                            int sourceIndex = sourceBase + column;
                            double value = values[sourceIndex];
                            if (double.IsNaN(value) || double.IsInfinity(value))
                                throw new ArgumentException(
                                    $"int4 streaming-store encoder cannot encode non-finite value at index {sourceIndex} (got {value}).",
                                    nameof(src));
                            double magnitude = Math.Abs(value);
                            if (magnitude > maxima[column]) maxima[column] = magnitude;
                        }
                    }

                    for (int column = 0; column < width; column++)
                    {
                        float scale = maxima[column] > 0.0 ? (float)(maxima[column] / 7.0) : 1f;
                        int transposedIndex = (columnStart + column) * sourceRows + rowStart;
                        WriteScaleAt(dst, 8 + (transposedIndex / groupSize) * 4, scale);
                        inverses[column] = 1.0 / scale;
                    }

                    for (int inputRow = rowStart; inputRow < rowStart + groupSize; inputRow++)
                    {
                        int sourceBase = inputRow * sourceColumns + columnStart;
                        for (int column = 0; column < width; column++)
                        {
                            int transposedIndex = (columnStart + column) * sourceRows + inputRow;
                            PackNibble(dst, dataOff, transposedIndex,
                                QuantOneInt4(values[sourceBase + column], inverses[column]));
                        }
                    }
                }
            });
            return;
        }

        void EncodeGroup(int group)
        {
            var values = src.Span;
            int baseI = group * groupSize;
            int len = Math.Min(groupSize, count - baseI);
            double amax = 0.0;
            for (int j = 0; j < len; j++)
            {
                int transposedIndex = baseI + j;
                int sourceIndex = (transposedIndex % sourceRows) * sourceColumns
                    + transposedIndex / sourceRows;
                double value = values[sourceIndex];
                if (double.IsNaN(value) || double.IsInfinity(value))
                    throw new ArgumentException(
                        $"int4 streaming-store encoder cannot encode non-finite value at index {sourceIndex} (got {value}).",
                        nameof(src));
                double magnitude = Math.Abs(value);
                if (magnitude > amax) amax = magnitude;
            }

            float scale = amax > 0.0 ? (float)(amax / 7.0) : 1f;
            WriteScaleAt(dst, 8 + group * 4, scale);
            double inv = 1.0 / scale;
            for (int j = 0; j < len; j++)
            {
                int transposedIndex = baseI + j;
                int sourceIndex = (transposedIndex % sourceRows) * sourceColumns
                    + transposedIndex / sourceRows;
                PackNibble(dst, dataOff, transposedIndex, QuantOneInt4(values[sourceIndex], inv));
            }
        }

        if ((groupSize & 1) == 0)
            Helpers.CpuParallelSettings.LightweightParallel(numGroups, count, EncodeGroup);
        else
            for (int group = 0; group < numGroups; group++) EncodeGroup(group);
    }

    /// <summary>int4 group-quant → fp32 (dequant). <paramref name="src"/> is the encoded buffer.</summary>
    internal static void DecodeInt4Float(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int count = ReadInt32(src, 0);
        int groupSize = ReadInt32(src, 4);
        int numGroups = Int4NumGroups(count, groupSize);
        int dataOff = Int4HeaderBytes(numGroups);
        for (int g = 0; g < numGroups; g++)
        {
            float scale = ReadScaleAt(src, 8 + g * 4);
            int baseI = g * groupSize;
            int len = Math.Min(groupSize, count - baseI);
            for (int j = 0; j < len; j++) dst[baseI + j] = UnpackNibble(src, dataOff, baseI + j) * scale;
        }
    }

    /// <summary>int4 group-quant → fp64.</summary>
    internal static void DecodeInt4Double(ReadOnlySpan<byte> src, Span<double> dst)
    {
        int count = ReadInt32(src, 0);
        int groupSize = ReadInt32(src, 4);
        int numGroups = Int4NumGroups(count, groupSize);
        int dataOff = Int4HeaderBytes(numGroups);
        for (int g = 0; g < numGroups; g++)
        {
            float scale = ReadScaleAt(src, 8 + g * 4);
            int baseI = g * groupSize;
            int len = Math.Min(groupSize, count - baseI);
            for (int j = 0; j < len; j++) dst[baseI + j] = UnpackNibble(src, dataOff, baseI + j) * (double)scale;
        }
    }

    // ── int4 compute-path extraction (for the no-upcast int4 GEMM) ──
    /// <summary>Element count stored in an int4 buffer header.</summary>
    internal static int Int4CountOf(ReadOnlySpan<byte> src) => ReadInt32(src, 0);
    /// <summary>Group size stored in an int4 buffer header.</summary>
    internal static int Int4GroupSizeOf(ReadOnlySpan<byte> src) => ReadInt32(src, 4);
    /// <summary>Per-group scales from an int4 buffer.</summary>
    internal static float[] Int4ScalesOf(ReadOnlySpan<byte> src)
    {
        int count = ReadInt32(src, 0);
        int groupSize = ReadInt32(src, 4);
        int numGroups = Int4NumGroups(count, groupSize);
        var s = new float[numGroups];
        for (int g = 0; g < numGroups; g++) s[g] = ReadScaleAt(src, 8 + g * 4);
        return s;
    }
    /// <summary>The <paramref name="count"/> sign-extended int4 weights (one per sbyte) from an int4 buffer.</summary>
    internal static sbyte[] Int4DataOf(ReadOnlySpan<byte> src, int count)
    {
        int groupSize = ReadInt32(src, 4);
        int numGroups = Int4NumGroups(count, groupSize);
        int dataOff = Int4HeaderBytes(numGroups);
        var d = new sbyte[count];
        for (int i = 0; i < count; i++) d[i] = (sbyte)UnpackNibble(src, dataOff, i);
        return d;
    }

    // ── Lossless: byte-plane shuffle + DEFLATE (EXACT, ~1.18x on fp weights) ──────────
    // Dense fp weights don't compress raw (~100%): the high-entropy mantissa bytes are
    // interleaved with the structured sign/exponent bytes. Byte-plane shuffle (SIMD, see
    // above) groups byte-k of every element together, so the sign+exponent plane — highly
    // repetitive for near-Gaussian weights — becomes a long low-entropy run. An ENTROPY coder
    // (Deflate's Huffman stage) then actually shrinks it (~1.18x); LZ4, being match-only with
    // no entropy stage, can't (~1.08x). Output = [1-byte flag][payload]: flag 1 = Deflate
    // (shuffled), 0 = raw shuffled (when it didn't shrink). This is the EXACT (lossless) store
    // — bit-for-bit — used by default in TRAINING where weights must stay exact; bf16/int8
    // give more (2x/4x) in inference at a precision cost.

    // Shuffle = transpose the [count × elem] byte matrix to [elem × count] (group byte-k of
    // every element). The naive whole-array strided pass thrashes cache/TLB (~256 MiB/s) and
    // was the reason lossless couldn't be a default. Fast paths:
    //   • fp32 (elem 4): AVX2 byte-plane transpose (unpack/permute), 32 elements/iter.
    //   • everything else / net471 / SIMD remainder: a CACHE-TILED scalar pass — same result
    //     as the naive loop but the strided source stays within an L1/L2-sized tile, which
    //     alone is several× faster than the whole-array version.
    private const int ShuffleTileElems = 2048; // tile * elem stays in L1/L2

    private static void BytePlaneShuffle(ReadOnlySpan<byte> src, Span<byte> dst, int elem)
    {
        int count = src.Length / elem;
#if NET5_0_OR_GREATER
        if (elem == 4 && Ssse3.IsSupported && count >= 4)
        {
            int vec = count & ~3; // largest multiple of 4
            Shuffle4Ssse3(src, dst, count, vec);
            ShuffleTailScalar(src, dst, elem, count, vec);
            return;
        }
#endif
        BytePlaneShuffleScalar(src, dst, elem, count, 0);
    }

    private static void BytePlaneUnshuffle(ReadOnlySpan<byte> src, Span<byte> dst, int elem)
    {
        int count = dst.Length / elem;
#if NET5_0_OR_GREATER
        if (elem == 4 && Ssse3.IsSupported && count >= 4)
        {
            int vec = count & ~3;
            Unshuffle4Ssse3(src, dst, count, vec);
            UnshuffleTailScalar(src, dst, elem, count, vec);
            return;
        }
#endif
        BytePlaneUnshuffleScalar(src, dst, elem, count, 0);
    }

    // Cache-tiled scalar transpose, from element `from` to `count`. Correctness reference
    // for the SIMD paths (the SIMD tests assert bit-identical output).
    private static void BytePlaneShuffleScalar(ReadOnlySpan<byte> src, Span<byte> dst, int elem, int count, int from)
    {
        for (int b0 = from; b0 < count; b0 += ShuffleTileElems)
        {
            int b1 = Math.Min(b0 + ShuffleTileElems, count);
            for (int k = 0; k < elem; k++)
            {
                int planeBase = k * count;
                for (int i = b0; i < b1; i++) dst[planeBase + i] = src[i * elem + k];
            }
        }
    }

    private static void BytePlaneUnshuffleScalar(ReadOnlySpan<byte> src, Span<byte> dst, int elem, int count, int from)
    {
        for (int b0 = from; b0 < count; b0 += ShuffleTileElems)
        {
            int b1 = Math.Min(b0 + ShuffleTileElems, count);
            for (int k = 0; k < elem; k++)
            {
                int planeBase = k * count;
                for (int i = b0; i < b1; i++) dst[i * elem + k] = src[planeBase + i];
            }
        }
    }

#if NET5_0_OR_GREATER
    // Scalar remainder for the SIMD prefix [vec, count). Element i's plane writes are at
    // dst[k*count + i] (shuffle) / read from there (unshuffle) — same layout as the SIMD body.
    private static void ShuffleTailScalar(ReadOnlySpan<byte> src, Span<byte> dst, int elem, int count, int vec)
    {
        for (int k = 0; k < elem; k++)
        {
            int planeBase = k * count;
            for (int i = vec; i < count; i++) dst[planeBase + i] = src[i * elem + k];
        }
    }

    private static void UnshuffleTailScalar(ReadOnlySpan<byte> src, Span<byte> dst, int elem, int count, int vec)
    {
        for (int k = 0; k < elem; k++)
        {
            int planeBase = k * count;
            for (int i = vec; i < count; i++) dst[i * elem + k] = src[planeBase + i];
        }
    }

    // SSSE3 byte-plane transpose for 4-byte elements. 16 bytes (4 floats) per iteration:
    // one pshufb groups the 4 elements' bytes by plane within a single 128-bit register
    // — no cross-lane ops, no second unpack pass — and the resulting four 32-bit lanes
    // scatter to four contiguous plane offsets. Bit-identical to BytePlaneShuffleScalar
    // (asserted by tests).
    // Self-inverse per-128-bit byte gather [0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15]:
    // applied to 4 elements' interleaved bytes it groups them by plane; applied to 4 planes'
    // grouped bytes it scatters them back to element order. Same mask both directions.
    private static readonly Vector128<byte> ByteGroupMask128 = Vector128.Create(
        (byte)0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);

    // SSSE3 byte-plane shuffle for 4-byte elements, 4 elements (16 bytes) per iteration. One
    // 128-bit pshufb groups the 4 elements' bytes by plane → [p0:4 p1:4 p2:4 p3:4]; the four
    // 32-bit lanes are then written to the four plane offsets. No cross-lane ops, so the output
    // is bit-identical to BytePlaneShuffleScalar (the SIMD prefix + scalar tail compose into
    // the exact scalar layout). Asserted by the round-trip + scalar-equality tests.
    private static unsafe void Shuffle4Ssse3(ReadOnlySpan<byte> src, Span<byte> dst, int count, int vec)
    {
        Vector128<byte> mask = ByteGroupMask128;
        fixed (byte* ps = src)
        fixed (byte* pd = dst)
        {
            for (int i = 0; i < vec; i += 4)
            {
                Vector128<int> g = Ssse3.Shuffle(Sse2.LoadVector128(ps + i * 4), mask).AsInt32();
                *(int*)(pd + 0 * count + i) = g.GetElement(0);
                *(int*)(pd + 1 * count + i) = g.GetElement(1);
                *(int*)(pd + 2 * count + i) = g.GetElement(2);
                *(int*)(pd + 3 * count + i) = g.GetElement(3);
            }
        }
    }

    // Inverse: gather one 32-bit lane from each of the 4 planes, pshufb back to element order.
    private static unsafe void Unshuffle4Ssse3(ReadOnlySpan<byte> src, Span<byte> dst, int count, int vec)
    {
        Vector128<byte> mask = ByteGroupMask128;
        fixed (byte* ps = src)
        fixed (byte* pd = dst)
        {
            for (int i = 0; i < vec; i += 4)
            {
                Vector128<int> g = Vector128.Create(
                    *(int*)(ps + 0 * count + i),
                    *(int*)(ps + 1 * count + i),
                    *(int*)(ps + 2 * count + i),
                    *(int*)(ps + 3 * count + i));
                Sse2.Store(pd + i * 4, Ssse3.Shuffle(g.AsByte(), mask));
            }
        }
    }
#endif

    // Emits the byte-plane shuffle of `src` to `dst` without materializing it, one plane tile at a
    // time through a pooled buffer. Byte-for-byte what BytePlaneShuffle would have written; see
    // EncodeLosslessBytes for why the intermediate is worth avoiding. The vectorized shuffle stays
    // in use on the decode side and on the didn't-shrink fallback, where a real buffer exists.
    private static void WriteShuffledPlanes(ReadOnlySpan<byte> src, int elem, Stream dst)
    {
        int count = src.Length / elem;
        // At least `elem` so the buffer can also hold the partial-element tail below.
        int tile = Math.Max(elem, Math.Min(count, ShuffleTileElems));
        byte[] buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(tile);
        try
        {
            for (int k = 0; k < elem; k++)
            {
                for (int i0 = 0; i0 < count; i0 += tile)
                {
                    int n = Math.Min(tile, count - i0);
                    for (int i = 0; i < n; i++) buffer[i] = src[(i0 + i) * elem + k];
                    dst.Write(buffer, 0, n);
                }
            }

            // BytePlaneShuffle only writes count*elem bytes into a dst the length of src, so a
            // partial trailing element leaves zeros behind. Both callers pass a whole number of
            // elements (MemoryMarshal.AsBytes over float/double), so this never fires — but emitting
            // the same zeros keeps the two paths byte-identical rather than merely equivalent on the
            // inputs that happen to occur. DecodeLosslessBytes requires the full length and would
            // throw on a short stream, so a divergence here would surface as a decode failure.
            int tail = src.Length - count * elem;
            if (tail > 0)
            {
                Array.Clear(buffer, 0, tail);
                dst.Write(buffer, 0, tail);
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    // DEFLATE (zlib's raw deflate) is the entropy coder: unlike LZ4 (match-only, no entropy
    // stage → ~1.08x on shuffled fp weights), Deflate's Huffman stage compresses the highly
    // repetitive sign/exponent byte-plane that the shuffle exposes → ~1.18x, bit-exact, at
    // ~1.1 GiB/s decode. It's in the BCL on both net471 and net5+ (no extra dependency).
    private static byte[] EncodeLosslessBytes(ReadOnlySpan<byte> raw, int elem)
    {
        // Shuffle straight into the compressor rather than materializing the shuffled copy.
        //
        // The shuffle is plane-major — dst[k*count + i] = src[i*elem + k] — so each plane is
        // contiguous in the output and the planes can be emitted in order, a tile at a time,
        // through a small pooled buffer. The bytes Deflate sees are identical either way; only the
        // N-sized intermediate goes away, and it was most of the peak. Deflate reaches about 1.18x
        // on shuffled fp weights (see the note above), so the old path held, at once: shuffled (N)
        // + a MemoryStream pre-sized to N + ToArray (0.85N) + a further array purely to prepend one
        // tag byte. InternImage's Huge size hit the 16 GiB ceiling inside it — first at
        // MemoryStream..ctor, then, once a redundant copy was removed upstream in WeightRegistry,
        // one allocation later at MemoryStream.ToArray. Writing the tag into the stream ahead of the
        // compressed bytes removes the prepend copy too, leaving the stream buffer and one ToArray.
        // The stream buffer is pooled chunks now, so ToArray is the only allocation: a streamed
        // training weight is re-encoded every time it is shed, and that buffer was the larger half
        // of the garbage the write-back produced (#2322).
        var ms = EncodeLosslessToStream(raw, elem, out byte[]? rawOut);
        if (ms is null)
            return rawOut ?? throw new InvalidOperationException("Lossless encode produced neither a stream nor raw bytes.");
        using (ms)
            return ms.ToArray();
    }

    /// <summary>
    /// The lossless encoding of <paramref name="raw"/>, left in a pooled stream so a caller that copies it straight
    /// into its destination skips <see cref="PooledChunkWriteStream.ToArray"/> (#2322 write-back). Returns null and
    /// sets <paramref name="rawShuffled"/> instead when compression did not shrink the payload. The caller disposes
    /// the stream.
    /// </summary>
    internal static PooledChunkWriteStream? EncodeLosslessToStream(ReadOnlySpan<byte> raw, int elem, out byte[]? rawShuffled)
    {
        rawShuffled = null;
        var ms = new PooledChunkWriteStream();
        try
        {
            ms.WriteByte(DeflateCompressedTag);
            using (var ds = CreateLosslessCompressor(ms))
                WriteShuffledPlanes(raw, elem, ds);

            // ms.Length counts the tag byte, so the compressed payload is ms.Length - LosslessTagLength.
            if (ms.Length - LosslessTagLength < raw.Length)
                return ms;
        }
        catch
        {
            ms.Dispose();
            throw;
        }

        ms.Dispose();
        // Didn't shrink (rare — tiny or high-entropy) — store the raw shuffled bytes so the
        // round-trip is still exact and never larger than shuffled + 1. Re-shuffling costs a second
        // pass on a path that is already the uncommon one, and it is what lets the common path
        // avoid holding the shuffled copy at all.
        rawShuffled = new byte[LosslessTagLength + raw.Length];
        rawShuffled[0] = RawShuffledTag;
        BytePlaneShuffle(raw, rawShuffled.AsSpan(LosslessTagLength), elem);
        return null;
    }

    // Run-length matches only (distance 1), no general LZ77 match search. What compresses in a
    // shuffled trained weight is the skewed sign/exponent plane, which is entropy, not repeats,
    // so the full match search costs the time without finding anything; a constant weight (a
    // zero-initialized projection, a LayerNorm gain) is one long run, which RLE still takes.
    // On 64 MiB of fp32, shuffled:
    //   Gaussian (std 0.02): level 6 encodes 32 MB/s at 1.175x; RLE 117 MB/s at 1.196x.
    //   all zeros / all ones: level 6 and RLE both ~1029x at over 3 GB/s. Huffman-only, which
    //   is a little faster on the Gaussian weight, manages only 7.95x here and decodes slower.
    // A training step re-encodes every updated weight it sheds, so at level 6 this encode was
    // about three quarters of a ParaformerLarge step (#2322). The output is ordinary Deflate,
    // so stored payloads from either setting decode the same way. Before .NET 9 the strategy
    // can't be chosen and the level stays at Optimal.
#if NET9_0_OR_GREATER
    // zlib's level under the RLE strategy. RLE has no match search for the level to tune, so the
    // fastest level costs nothing in ratio (level 6 RLE measured the same 1.196x).
    private const int RleCompressionLevel = 1;
#endif

    private static DeflateStream CreateLosslessCompressor(Stream destination)
    {
#if NET9_0_OR_GREATER
        return new DeflateStream(destination, new ZLibCompressionOptions
        {
            CompressionLevel = RleCompressionLevel,
            CompressionStrategy = ZLibCompressionStrategy.RunLengthEncoding,
        }, leaveOpen: true);
#else
        return new DeflateStream(destination, CompressionLevel.Optimal, leaveOpen: true);
#endif
    }

    private static void DecodeLosslessBytes(ReadOnlySpan<byte> src, Span<byte> dstRaw, int elem)
    {
        if (src.Length < LosslessTagLength)
            throw new ArgumentException("Lossless payload too short.", nameof(src));
        int shuffledLen = dstRaw.Length;
        byte flag = src[0];
        var payload = src.Slice(LosslessTagLength);
        if (flag == DeflateCompressedTag)
        {
            // Inflate straight from the caller's bytes into the destination. This runs on every
            // re-materialization of a streamed training weight, so the copy of the compressed
            // payload and the full-size shuffled intermediate it used to make were most of the
            // garbage a training step produced (#2322).
            int dec = payload.IsEmpty ? 0 : InflateShuffledPlanes(payload, dstRaw, elem);
            if (dec != shuffledLen)
                throw new InvalidOperationException($"Lossless decode: Deflate produced {dec} bytes, expected {shuffledLen}.");
        }
        else
        {
            if (payload.Length != shuffledLen)
                throw new InvalidOperationException($"Lossless decode: raw payload {payload.Length} bytes, expected {shuffledLen}.");
            BytePlaneUnshuffle(payload, dstRaw, elem);
        }
    }

    private static unsafe int InflateShuffledPlanes(ReadOnlySpan<byte> payload, Span<byte> dst, int elem)
    {
        fixed (byte* p = payload)
        {
            using var ms = new UnmanagedMemoryStream(p, payload.Length);
            using var ds = new DeflateStream(ms, CompressionMode.Decompress);
            return ReadShuffledPlanes(ds, dst, elem);
        }
    }

    // The inverse of WriteShuffledPlanes: reads the plane-major stream a tile at a time through a
    // small pooled buffer and scatters each tile into its byte plane of dst. Returns the number of
    // bytes read, which differs from dst.Length when the stream ends early or holds more than dst
    // (it probes for one byte past the end, so a payload for a larger weight is rejected rather
    // than truncated). Like BytePlaneUnshuffle, it leaves a partial trailing element of dst untouched.
    private static int ReadShuffledPlanes(Stream src, Span<byte> dst, int elem)
    {
        int count = dst.Length / elem;
        int tile = Math.Max(elem, Math.Min(count, ShuffleTileElems));
        byte[] buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(tile);
        int total = 0;
        try
        {
            for (int k = 0; k < elem; k++)
            {
                for (int i0 = 0; i0 < count; i0 += tile)
                {
                    int n = Math.Min(tile, count - i0);
                    int got = ReadUpTo(src, buffer, n);
                    total += got;
                    if (got < n) return total;
                    for (int i = 0; i < n; i++) dst[(i0 + i) * elem + k] = buffer[i];
                }
            }

            int tail = dst.Length - count * elem;
            if (tail > 0) total += ReadUpTo(src, buffer, tail);
            total += ReadUpTo(src, buffer, 1);
            return total;
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private static int ReadUpTo(Stream src, byte[] buffer, int count)
    {
        int read = 0, r;
        while (read < count && (r = src.Read(buffer, read, count - read)) > 0) read += r;
        return read;
    }

    // ── Test hooks (InternalsVisibleTo) — exercise the shuffle transform directly so tests
    //    can assert the SIMD path is bit-identical to the scalar reference + invertible. ──
    internal static byte[] ShuffleForTest(ReadOnlySpan<byte> raw, int elem)
    {
        var d = new byte[raw.Length];
        BytePlaneShuffle(raw, d, elem);
        return d;
    }

    internal static byte[] ShuffleScalarForTest(ReadOnlySpan<byte> raw, int elem)
    {
        var d = new byte[raw.Length];
        BytePlaneShuffleScalar(raw, d, elem, raw.Length / elem, 0);
        return d;
    }

    internal static byte[] UnshuffleForTest(ReadOnlySpan<byte> shuffled, int elem)
    {
        var d = new byte[shuffled.Length];
        BytePlaneUnshuffle(shuffled, d, elem);
        return d;
    }

    /// <summary>fp32 → lossless (byte-shuffle + Deflate). Returns a variable-size buffer.</summary>
    internal static byte[] EncodeLosslessFloat(ReadOnlySpan<float> src)
        => EncodeLosslessBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(src), 4);

    /// <summary>fp64 → lossless.</summary>
    internal static byte[] EncodeLosslessDouble(ReadOnlySpan<double> src)
        => EncodeLosslessBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(src), 8);

    /// <summary>lossless → fp32 (exact round-trip).</summary>
    internal static void DecodeLosslessFloat(ReadOnlySpan<byte> src, Span<float> dst)
        => DecodeLosslessBytes(src, System.Runtime.InteropServices.MemoryMarshal.AsBytes(dst), 4);

    /// <summary>lossless → fp64 (exact round-trip).</summary>
    internal static void DecodeLosslessDouble(ReadOnlySpan<byte> src, Span<double> dst)
        => DecodeLosslessBytes(src, System.Runtime.InteropServices.MemoryMarshal.AsBytes(dst), 8);
}
