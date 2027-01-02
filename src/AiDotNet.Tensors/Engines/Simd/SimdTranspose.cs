using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// Out-of-place 2D and batched 2D transpose (<c>dst[b, c, r] = src[b, r, c]</c>) of row-major buffers,
/// using AVX2 register transposes (4x4 for double, 8x8 for float) inside L1 cache-blocked tiles,
/// parallelized via <see cref="PersistentParallelExecutor"/>, with non-temporal streaming stores
/// for large buffers (&gt;= 4M floats) to eliminate write-allocate cache traffic.
/// </summary>
internal static class SimdTranspose
{
    // 32x32 floats = 4 KB per tile (fits comfortably in 32 KB L1D with zero conflict misses even on power-of-2 strides).
    private const int FloatTile = 32;

    // 32x32 doubles = 8 KB per tile.
    private const int DoubleTile = 32;

    // Below this many elements a parallel dispatch costs more than it saves.
    private const long ParallelThreshold = 1L << 16;

    // Above 4M floats (16 MB), destination exceeds L2/L3 per-core share: use non-temporal stores (vmovntps)
    // to bypass cache write-allocate and halve memory traffic.
    private const long NonTemporalFloatThreshold = 4_000_000L;

    [MethodImpl(Hot)]
    public static unsafe void Transpose(ReadOnlySpan<double> src, Span<double> dst, int rows, int cols)
    {
        ValidateLengths(src.Length, dst.Length, rows, cols);
        if (rows == 0 || cols == 0) return;
        fixed (double* s = src, d = dst)
        {
            nint sp = (nint)s, dp = (nint)d;
            int dstRowTiles = (cols + DoubleTile - 1) / DoubleTile;
            long total = (long)rows * cols;
            if (total < ParallelThreshold || dstRowTiles == 1 || CpuParallelSettings.MaxDegreeOfParallelism <= 1)
            {
                for (int t = 0; t < dstRowTiles; t++)
                    TransposeDstRowTile((double*)sp, (double*)dp, rows, cols, t * DoubleTile);
                return;
            }

            PersistentParallelExecutor.Instance.Execute(dstRowTiles, [MethodImpl(Hot)] (t) =>
                TransposeDstRowTile((double*)sp, (double*)dp, rows, cols, t * DoubleTile));
        }
    }

    [MethodImpl(Hot)]
    public static unsafe void Transpose(ReadOnlySpan<float> src, Span<float> dst, int rows, int cols)
    {
        ValidateLengths(src.Length, dst.Length, rows, cols);
        if (rows == 0 || cols == 0) return;
        fixed (float* s = src, d = dst)
        {
            nint sp = (nint)s, dp = (nint)d;
            int dstRowTiles = (cols + FloatTile - 1) / FloatTile;
            long total = (long)rows * cols;
            bool useNonTemporal = Avx.IsSupported && total >= NonTemporalFloatThreshold && (rows & 7) == 0;

            if (total < ParallelThreshold || dstRowTiles == 1 || CpuParallelSettings.MaxDegreeOfParallelism <= 1)
            {
                if (useNonTemporal)
                {
                    for (int t = 0; t < dstRowTiles; t++)
                        TransposeDstRowTileNonTemporal((float*)sp, (float*)dp, rows, cols, t * FloatTile);
                    Sse.StoreFence();
                }
                else
                {
                    for (int t = 0; t < dstRowTiles; t++)
                        TransposeDstRowTile((float*)sp, (float*)dp, rows, cols, t * FloatTile);
                }
                return;
            }

            if (useNonTemporal)
            {
                PersistentParallelExecutor.Instance.Execute(dstRowTiles, [MethodImpl(Hot)] (t) =>
                {
                    TransposeDstRowTileNonTemporal((float*)sp, (float*)dp, rows, cols, t * FloatTile);
                    Sse.StoreFence();
                });
            }
            else
            {
                PersistentParallelExecutor.Instance.Execute(dstRowTiles, [MethodImpl(Hot)] (t) =>
                    TransposeDstRowTile((float*)sp, (float*)dp, rows, cols, t * FloatTile));
            }
        }
    }

    /// <summary>
    /// Out-of-place batched 2D transpose (<c>dst[b, c, r] = src[b, r, c]</c>) for 4D layout permutes
    /// such as NCHW&lt;-&gt;NHWC where each batch item is an independent <c>[rows, cols] -&gt; [cols, rows]</c> transpose.
    /// </summary>
    [MethodImpl(Hot)]
    public static unsafe void TransposeBatched(ReadOnlySpan<float> src, Span<float> dst, int batch, int rows, int cols)
    {
        long planeSize = (long)rows * cols;
        long total = batch * planeSize;
        if (batch < 0 || rows < 0 || cols < 0 || src.Length < total || dst.Length < total)
            throw new ArgumentException("Source and destination must each hold at least batch * rows * cols elements.");
        if (total == 0) return;

        if (batch == 1)
        {
            Transpose(src, dst, rows, cols);
            return;
        }

        fixed (float* s = src, d = dst)
        {
            nint sp = (nint)s, dp = (nint)d;
            int dstRowTiles = (cols + FloatTile - 1) / FloatTile;
            bool useNonTemporal = Avx.IsSupported && total >= NonTemporalFloatThreshold && (rows & 7) == 0;

            if (total < ParallelThreshold || CpuParallelSettings.MaxDegreeOfParallelism <= 1)
            {
                for (int b = 0; b < batch; b++)
                {
                    float* sb = (float*)sp + b * planeSize;
                    float* db = (float*)dp + b * planeSize;
                    if (useNonTemporal)
                    {
                        for (int t = 0; t < dstRowTiles; t++)
                            TransposeDstRowTileNonTemporal(sb, db, rows, cols, t * FloatTile);
                    }
                    else
                    {
                        for (int t = 0; t < dstRowTiles; t++)
                            TransposeDstRowTile(sb, db, rows, cols, t * FloatTile);
                    }
                }
                if (useNonTemporal) Sse.StoreFence();
                return;
            }

            int maxParticipants = PersistentParallelExecutor.Instance.MaxParticipants;
            if (batch >= maxParticipants)
            {
                // One chunk per batch item: zero cross-batch contention and L2-resident planes.
                PersistentParallelExecutor.Instance.Execute(batch, [MethodImpl(Hot)] (b) =>
                {
                    float* sb = (float*)sp + b * planeSize;
                    float* db = (float*)dp + b * planeSize;
                    if (useNonTemporal)
                    {
                        for (int t = 0; t < dstRowTiles; t++)
                            TransposeDstRowTileNonTemporal(sb, db, rows, cols, t * FloatTile);
                        Sse.StoreFence();
                    }
                    else
                    {
                        for (int t = 0; t < dstRowTiles; t++)
                            TransposeDstRowTile(sb, db, rows, cols, t * FloatTile);
                    }
                });
            }
            else
            {
                int totalChunks = batch * dstRowTiles;
                PersistentParallelExecutor.Instance.Execute(totalChunks, [MethodImpl(Hot)] (chunk) =>
                {
                    int b = chunk / dstRowTiles;
                    int t = chunk - b * dstRowTiles;
                    float* sb = (float*)sp + b * planeSize;
                    float* db = (float*)dp + b * planeSize;
                    if (useNonTemporal)
                    {
                        TransposeDstRowTileNonTemporal(sb, db, rows, cols, t * FloatTile);
                        Sse.StoreFence();
                    }
                    else
                    {
                        TransposeDstRowTile(sb, db, rows, cols, t * FloatTile);
                    }
                });
            }
        }
    }

    /// <summary>Out-of-place batched 2D transpose for double.</summary>
    [MethodImpl(Hot)]
    public static unsafe void TransposeBatched(ReadOnlySpan<double> src, Span<double> dst, int batch, int rows, int cols)
    {
        long planeSize = (long)rows * cols;
        long total = batch * planeSize;
        if (batch < 0 || rows < 0 || cols < 0 || src.Length < total || dst.Length < total)
            throw new ArgumentException("Source and destination must each hold at least batch * rows * cols elements.");
        if (total == 0) return;

        if (batch == 1)
        {
            Transpose(src, dst, rows, cols);
            return;
        }

        fixed (double* s = src, d = dst)
        {
            nint sp = (nint)s, dp = (nint)d;
            int dstRowTiles = (cols + DoubleTile - 1) / DoubleTile;

            if (total < ParallelThreshold || CpuParallelSettings.MaxDegreeOfParallelism <= 1)
            {
                for (int b = 0; b < batch; b++)
                {
                    double* sb = (double*)sp + b * planeSize;
                    double* db = (double*)dp + b * planeSize;
                    for (int t = 0; t < dstRowTiles; t++)
                        TransposeDstRowTile(sb, db, rows, cols, t * DoubleTile);
                }
                return;
            }

            int totalChunks = batch * dstRowTiles;
            PersistentParallelExecutor.Instance.Execute(totalChunks, [MethodImpl(Hot)] (chunk) =>
            {
                int b = chunk / dstRowTiles;
                int t = chunk - b * dstRowTiles;
                TransposeDstRowTile((double*)sp + b * planeSize, (double*)dp + b * planeSize, rows, cols, t * DoubleTile);
            });
        }
    }

    /// <summary>The float transpose on the calling thread only, for callers that are already parallel tasks.</summary>
    internal static unsafe void TransposeSerial([ReadOnlyOperand] float* src, float* dst, int rows, int cols)
    {
        int dstRowTiles = (cols + FloatTile - 1) / FloatTile;
        for (int t = 0; t < dstRowTiles; t++)
            TransposeDstRowTile(src, dst, rows, cols, t * FloatTile);
    }

    private static void ValidateLengths(int srcLength, int dstLength, int rows, int cols)
    {
        long total = (long)rows * cols;
        if (rows < 0 || cols < 0 || srcLength < total || dstLength < total)
            throw new ArgumentException("Source and destination must each hold at least rows * cols elements.");
    }

    [MethodImpl(Hot)]
    private static unsafe void TransposeDstRowTile([ReadOnlyOperand] double* src, double* dst, int rows, int cols, int j0)
    {
        int jEnd = Math.Min(j0 + DoubleTile, cols);
        for (int i0 = 0; i0 < rows; i0 += DoubleTile)
        {
            int iEnd = Math.Min(i0 + DoubleTile, rows);
            int i = i0;
            if (Avx.IsSupported)
            {
                for (; i + 4 <= iEnd; i += 4)
                {
                    int j = j0;
                    for (; j + 4 <= jEnd; j += 4)
                        Transpose4x4(src + (long)i * cols + j, cols, dst + (long)j * rows + i, rows);
                    for (; j < jEnd; j++)
                        for (int ii = i; ii < i + 4; ii++)
                            dst[(long)j * rows + ii] = src[(long)ii * cols + j];
                }
            }

            for (; i < iEnd; i++)
                for (int j = j0; j < jEnd; j++)
                    dst[(long)j * rows + i] = src[(long)i * cols + j];
        }
    }

    [MethodImpl(Hot)]
    private static unsafe void TransposeDstRowTile([ReadOnlyOperand] float* src, float* dst, int rows, int cols, int j0)
    {
        int jEnd = Math.Min(j0 + FloatTile, cols);
        for (int i0 = 0; i0 < rows; i0 += FloatTile)
        {
            int iEnd = Math.Min(i0 + FloatTile, rows);
            int i = i0;
            if (Avx.IsSupported)
            {
                for (; i + 8 <= iEnd; i += 8)
                {
                    int j = j0;
                    for (; j + 8 <= jEnd; j += 8)
                        Transpose8x8(src + (long)i * cols + j, cols, dst + (long)j * rows + i, rows);
                    for (; j < jEnd; j++)
                        for (int ii = i; ii < i + 8; ii++)
                            dst[(long)j * rows + ii] = src[(long)ii * cols + j];
                }
            }

            for (; i < iEnd; i++)
                for (int j = j0; j < jEnd; j++)
                    dst[(long)j * rows + i] = src[(long)i * cols + j];
        }
    }

    /// <summary>
    /// Non-temporal streaming variant of <see cref="TransposeDstRowTile(float*, float*, int, int, int)"/>.
    /// Precondition: <c>Avx.IsSupported</c> and <c>(rows &amp; 7) == 0</c>.
    /// Aligns the starting row index so every 8x8 destination store is 32-byte aligned for <c>vmovntps</c>.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void TransposeDstRowTileNonTemporal([ReadOnlyOperand] float* src, float* dst, int rows, int cols, int j0)
    {
        int jEnd = Math.Min(j0 + FloatTile, cols);
        // Compute float offset [0..7] to reach a 32-byte aligned destination address.
        // Because rows % 8 == 0, every dst + j * rows + alignOffset is also 32-byte aligned.
        int alignOffset = (int)((32 - ((nint)dst & 31)) & 31) >> 2;
        if (alignOffset > rows) alignOffset = rows;

        // Handle unaligned prefix rows [0, alignOffset) with regular stores.
        for (int i = 0; i < alignOffset; i++)
            for (int j = j0; j < jEnd; j++)
                dst[(long)j * rows + i] = src[(long)i * cols + j];

        for (int i0 = alignOffset; i0 < rows; i0 += FloatTile)
        {
            int iEnd = Math.Min(i0 + FloatTile, rows);
            int i = i0;
            for (; i + 8 <= iEnd; i += 8)
            {
                int j = j0;
                for (; j + 8 <= jEnd; j += 8)
                    Transpose8x8NonTemporal(src + (long)i * cols + j, cols, dst + (long)j * rows + i, rows);
                for (; j < jEnd; j++)
                    for (int ii = i; ii < i + 8; ii++)
                        dst[(long)j * rows + ii] = src[(long)ii * cols + j];
            }

            for (; i < iEnd; i++)
                for (int j = j0; j < jEnd; j++)
                    dst[(long)j * rows + i] = src[(long)i * cols + j];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Transpose4x4([ReadOnlyOperand] double* s, int sStride, double* d, int dStride)
    {
        var r0 = Avx.LoadVector256(s);
        var r1 = Avx.LoadVector256(s + sStride);
        var r2 = Avx.LoadVector256(s + 2L * sStride);
        var r3 = Avx.LoadVector256(s + 3L * sStride);

        var t0 = Avx.UnpackLow(r0, r1);
        var t1 = Avx.UnpackHigh(r0, r1);
        var t2 = Avx.UnpackLow(r2, r3);
        var t3 = Avx.UnpackHigh(r2, r3);

        Avx.Store(d, Avx.Permute2x128(t0, t2, 0x20));
        Avx.Store(d + dStride, Avx.Permute2x128(t1, t3, 0x20));
        Avx.Store(d + 2L * dStride, Avx.Permute2x128(t0, t2, 0x31));
        Avx.Store(d + 3L * dStride, Avx.Permute2x128(t1, t3, 0x31));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Transpose8x8([ReadOnlyOperand] float* s, int sStride, float* d, int dStride)
    {
        var r0 = Avx.LoadVector256(s);
        var r1 = Avx.LoadVector256(s + sStride);
        var r2 = Avx.LoadVector256(s + 2L * sStride);
        var r3 = Avx.LoadVector256(s + 3L * sStride);
        var r4 = Avx.LoadVector256(s + 4L * sStride);
        var r5 = Avx.LoadVector256(s + 5L * sStride);
        var r6 = Avx.LoadVector256(s + 6L * sStride);
        var r7 = Avx.LoadVector256(s + 7L * sStride);

        var t0 = Avx.UnpackLow(r0, r1);
        var t1 = Avx.UnpackHigh(r0, r1);
        var t2 = Avx.UnpackLow(r2, r3);
        var t3 = Avx.UnpackHigh(r2, r3);
        var t4 = Avx.UnpackLow(r4, r5);
        var t5 = Avx.UnpackHigh(r4, r5);
        var t6 = Avx.UnpackLow(r6, r7);
        var t7 = Avx.UnpackHigh(r6, r7);

        var u0 = Avx.Shuffle(t0, t2, 0x44);
        var u1 = Avx.Shuffle(t0, t2, 0xEE);
        var u2 = Avx.Shuffle(t1, t3, 0x44);
        var u3 = Avx.Shuffle(t1, t3, 0xEE);
        var u4 = Avx.Shuffle(t4, t6, 0x44);
        var u5 = Avx.Shuffle(t4, t6, 0xEE);
        var u6 = Avx.Shuffle(t5, t7, 0x44);
        var u7 = Avx.Shuffle(t5, t7, 0xEE);

        Avx.Store(d, Avx.Permute2x128(u0, u4, 0x20));
        Avx.Store(d + dStride, Avx.Permute2x128(u1, u5, 0x20));
        Avx.Store(d + 2L * dStride, Avx.Permute2x128(u2, u6, 0x20));
        Avx.Store(d + 3L * dStride, Avx.Permute2x128(u3, u7, 0x20));
        Avx.Store(d + 4L * dStride, Avx.Permute2x128(u0, u4, 0x31));
        Avx.Store(d + 5L * dStride, Avx.Permute2x128(u1, u5, 0x31));
        Avx.Store(d + 6L * dStride, Avx.Permute2x128(u2, u6, 0x31));
        Avx.Store(d + 7L * dStride, Avx.Permute2x128(u3, u7, 0x31));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Transpose8x8NonTemporal([ReadOnlyOperand] float* s, int sStride, float* d, int dStride)
    {
        var r0 = Avx.LoadVector256(s);
        var r1 = Avx.LoadVector256(s + sStride);
        var r2 = Avx.LoadVector256(s + 2L * sStride);
        var r3 = Avx.LoadVector256(s + 3L * sStride);
        var r4 = Avx.LoadVector256(s + 4L * sStride);
        var r5 = Avx.LoadVector256(s + 5L * sStride);
        var r6 = Avx.LoadVector256(s + 6L * sStride);
        var r7 = Avx.LoadVector256(s + 7L * sStride);

        var t0 = Avx.UnpackLow(r0, r1);
        var t1 = Avx.UnpackHigh(r0, r1);
        var t2 = Avx.UnpackLow(r2, r3);
        var t3 = Avx.UnpackHigh(r2, r3);
        var t4 = Avx.UnpackLow(r4, r5);
        var t5 = Avx.UnpackHigh(r4, r5);
        var t6 = Avx.UnpackLow(r6, r7);
        var t7 = Avx.UnpackHigh(r6, r7);

        var u0 = Avx.Shuffle(t0, t2, 0x44);
        var u1 = Avx.Shuffle(t0, t2, 0xEE);
        var u2 = Avx.Shuffle(t1, t3, 0x44);
        var u3 = Avx.Shuffle(t1, t3, 0xEE);
        var u4 = Avx.Shuffle(t4, t6, 0x44);
        var u5 = Avx.Shuffle(t4, t6, 0xEE);
        var u6 = Avx.Shuffle(t5, t7, 0x44);
        var u7 = Avx.Shuffle(t5, t7, 0xEE);

        Avx.StoreAlignedNonTemporal(d, Avx.Permute2x128(u0, u4, 0x20));
        Avx.StoreAlignedNonTemporal(d + dStride, Avx.Permute2x128(u1, u5, 0x20));
        Avx.StoreAlignedNonTemporal(d + 2L * dStride, Avx.Permute2x128(u2, u6, 0x20));
        Avx.StoreAlignedNonTemporal(d + 3L * dStride, Avx.Permute2x128(u3, u7, 0x20));
        Avx.StoreAlignedNonTemporal(d + 4L * dStride, Avx.Permute2x128(u0, u4, 0x31));
        Avx.StoreAlignedNonTemporal(d + 5L * dStride, Avx.Permute2x128(u1, u5, 0x31));
        Avx.StoreAlignedNonTemporal(d + 6L * dStride, Avx.Permute2x128(u2, u6, 0x31));
        Avx.StoreAlignedNonTemporal(d + 7L * dStride, Avx.Permute2x128(u3, u7, 0x31));
    }
}
#endif
