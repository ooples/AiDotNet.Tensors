// Copyright (c) CrowdTrainer LLC. All rights reserved.
//
// Float-native, batch-vectorized radix-2 Cooley-Tukey FFT.
//
// The generic TransformComplex1D reference does one length-N FFT per row in
// DOUBLE (float input -> per-element ToDouble, a per-row double[2N] scratch, a
// per-call twiddle/bit-reversal table inside FftKernels.Transform1D, then
// FromDouble back). On a batched float workload ([B, 2N]) that means B tiny
// transforms, B scratch allocations, and full float<->double conversion — it
// loses to a single cache-blocked BLAS DFT matmul by ~30x and allocates ~6x the
// output size per call.
//
// This kernel instead vectorizes ACROSS the batch. Data is transposed into SoA
// planes re/im laid out [position, batch] so that for a fixed transform position
// the B batch values are contiguous. Every radix-2 butterfly is then a pure
// SVec op across the batch lanes with NO cross-lane shuffle; the twiddle
// for a butterfly is a scalar broadcast to all lanes. Twiddle + bit-reversal
// tables are computed once and cached. Work is split into batch-contiguous chunks
// across cores (each chunk is an independent set of transforms, cache-local
// through all log2(N) stages). End-to-end float, pooled scratch, single output
// allocation.

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
#if NET7_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using SVec = System.Numerics.Vector<float>;

namespace AiDotNet.Tensors.LinearAlgebra.Fft;

internal static class FftBatchFloat
{
    private const long ParallelWorkThreshold = 4096L;
    public static bool IsPowerOfTwo(int x) => x > 0 && (x & (x - 1)) == 0;

    // Byte-bounded LRU of FFT tables per (n, inverse). Twiddle sign depends on direction; the bit-reversal
    // permutation (brev) does NOT, so it is shared between the forward and inverse entries for a given n
    // rather than duplicated. Without a bound, varied/large transform sizes would root hundreds of MB for
    // the process lifetime — the LRU evicts least-recently-used entries once the cap is exceeded.
    private sealed class TableEntry
    {
        public long Key;
        public int N;
        public int[] Brev = default!;
        public float[] TwR = default!;
        public float[] TwI = default!;
    }

    private static readonly Dictionary<long, LinkedListNode<TableEntry>> _cache = new();
    private static readonly LinkedList<TableEntry> _lru = new();   // front = least-recently-used
    private static long _cacheBytes;
    private static readonly object _cacheLock = new();

    // Cap the twiddle-table memory (twR + twI = 8 bytes/element per direction). 64 MB holds both directions
    // of transforms up to ~4M points at once; beyond that the LRU recycles. The shared brev (4 bytes/element)
    // rides along on the live entries and is reclaimed once both direction entries for an n are evicted.
    private const long MaxCacheBytes = 64L * 1024 * 1024;

    private static long TwiddleBytes(int n) => 8L * n;

    private static (int[] brev, float[] twR, float[] twI) GetTables(int n, bool inverse)
    {
        long key = ((long)n << 1) | (inverse ? 1L : 0L);
        lock (_cacheLock)
        {
            if (_cache.TryGetValue(key, out var hitNode))
            {
                _lru.Remove(hitNode);
                _lru.AddLast(hitNode);
                var h = hitNode.Value;
                return (h.Brev, h.TwR, h.TwI);
            }

            int logn = 0; while ((1 << logn) < n) logn++;   // n is pow2 → exact log2 (net471-portable)

            // Reuse the direction-independent bit-reversal permutation from the sibling (n, !inverse) entry
            // if it is already cached, instead of building a second identical array.
            long siblingKey = ((long)n << 1) | (inverse ? 0L : 1L);
            int[] brev;
            if (_cache.TryGetValue(siblingKey, out var sibNode))
            {
                brev = sibNode.Value.Brev;
            }
            else
            {
                brev = new int[n];
                for (int i = 0; i < n; i++)
                {
                    int r = 0, x = i;
                    for (int b = 0; b < logn; b++) { r = (r << 1) | (x & 1); x >>= 1; }
                    brev[i] = r;
                }
            }

            // Twiddles for stage lengths 2,4,...,n; k in [0, len/2). Total n-1 entries.
            var twR = new float[n];
            var twI = new float[n];
            double sign = inverse ? 1.0 : -1.0;
            int off = 0;
            for (int len = 2; len <= n; len <<= 1)
            {
                int half = len >> 1;
                for (int k = 0; k < half; k++)
                {
                    double ang = sign * 2.0 * Math.PI * k / len;
                    twR[off + k] = (float)Math.Cos(ang);
                    twI[off + k] = (float)Math.Sin(ang);
                }
                off += half;
            }

            var node = _lru.AddLast(new TableEntry { Key = key, N = n, Brev = brev, TwR = twR, TwI = twI });
            _cache[key] = node;
            _cacheBytes += TwiddleBytes(n);

            // Evict least-recently-used entries until under the cap (never evict the entry just added).
            while (_cacheBytes > MaxCacheBytes && _lru.First is { } oldest && oldest.Value.Key != key)
            {
                _lru.RemoveFirst();
                _cache.Remove(oldest.Value.Key);
                _cacheBytes -= TwiddleBytes(oldest.Value.N);
            }

            return (brev, twR, twI);
        }
    }

    /// <summary>
    /// Transform interleaved-complex rows [batch, 2*nIn] into [batch, 2*n] in
    /// float, vectorized across the batch. Zero-pads (n &gt; nIn) or crops
    /// (n &lt; nIn) like the reference. Returns false (handles nothing) if n is
    /// not a power of two — caller falls back to the generic double path.
    /// </summary>
    public static bool TryTransform(
        float[] inData, int inStride,
        float[] outData, int outStride,
        int batch, int nIn, int n, bool inverse, FftNorm norm)
    {
        if (!IsPowerOfTwo(n)) return false;
        if (batch <= 0) return true;

        var (brev, twR, twI) = GetTables(n, inverse);

        float scale = norm switch
        {
            FftNorm.Backward => inverse ? 1f / n : 1f,
            FftNorm.Forward => inverse ? 1f : 1f / n,
            FftNorm.Ortho => (float)(1.0 / Math.Sqrt(n)),
            // Reject unknown normalization values rather than silently disabling scaling (scale 1f).
            // The generic FftKernels.ScaleFor throws for these, so this fast path must too — otherwise the
            // result would depend on element type / transform length.
            _ => throw new ArgumentOutOfRangeException(nameof(norm), norm, "Unknown FFT normalization mode."),
        };

        int W = SVec.Count;
        int copy = Math.Min(nIn, n);
        bool pad = copy < n;

        int procs = Math.Max(1, Environment.ProcessorCount);
        // Ensure each parallel chunk has at least W (SIMD width) batch lanes so the
        // batch-vectorized radix-2 butterfly actually executes SIMD instructions, and
        // avoid parallel dispatch overhead for small transforms.
        int minChunk = Math.Max(W, 8);
        int maxChunksByWork = (int)Math.Max(1L, ((long)batch * n) / 2048L);
        int maxChunksByBatch = Math.Max(1, batch / minChunk);
        int numChunks = Math.Min(procs, Math.Min(maxChunksByWork, maxChunksByBatch));
        int chunk = (batch + numChunks - 1) / numChunks;

        if (numChunks <= 1)
        {
            TransformChunk(inData, inStride, outData, outStride, 0, batch, n, copy, pad, scale, brev, twR, twI);
            return true;
        }

        AiDotNet.Tensors.Helpers.CpuParallelSettings.LightweightParallel(numChunks, c =>
        {
            int b0 = c * chunk;
            int b1 = Math.Min(batch, b0 + chunk);
            int lb = b1 - b0;
            if (lb <= 0) return;

            TransformChunk(inData, inStride, outData, outStride, b0, lb, n, copy, pad, scale, brev, twR, twI);
        });
        return true;
    }

    private static void TransformChunk(
        float[] inData, int inStride,
        float[] outData, int outStride,
        int b0, int lb, int n, int copy, bool pad, float scale,
        int[] brev, float[] twR, float[] twI)
    {
        int W = SVec.Count;
        var pool = ArrayPool<float>.Shared;
        float[] re = pool.Rent(n * lb);
        float[] im = pool.Rent(n * lb);
        try
        {
            if (pad)
            {
                Array.Clear(re, 0, n * lb);
                Array.Clear(im, 0, n * lb);
            }

            // ---- transpose + bit-reversal IN: re[brev(i)*lb + bb] = row-b pos-i ----
            for (int bb = 0; bb < lb; bb++)
            {
                int inBase = (b0 + bb) * inStride;
                for (int i = 0; i < copy; i++)
                {
                    int j = brev[i];
                    re[j * lb + bb] = inData[inBase + 2 * i];
                    im[j * lb + bb] = inData[inBase + 2 * i + 1];
                }
            }

            // ---- radix-2 stages, SIMD across the batch lanes ----
            RunRadix2Stages(re, im, lb, n, twR, twI);

            // ---- transpose OUT + norm ----
            if (scale == 1f)
            {
                for (int bb = 0; bb < lb; bb++)
                {
                    int outBase = (b0 + bb) * outStride;
                    for (int i = 0; i < n; i++)
                    {
                        outData[outBase + 2 * i] = re[i * lb + bb];
                        outData[outBase + 2 * i + 1] = im[i * lb + bb];
                    }
                }
            }
            else
            {
                for (int bb = 0; bb < lb; bb++)
                {
                    int outBase = (b0 + bb) * outStride;
                    for (int i = 0; i < n; i++)
                    {
                        outData[outBase + 2 * i] = re[i * lb + bb] * scale;
                        outData[outBase + 2 * i + 1] = im[i * lb + bb] * scale;
                    }
                }
            }
        }
        finally
        {
            pool.Return(re);
            pool.Return(im);
        }
    }

    private static unsafe void RunRadix2Stages(float[] re, float[] im, int lb, int n, float[] twR, float[] twI)
    {
#if NET7_0_OR_GREATER
        if (Avx.IsSupported && Fma.IsSupported && lb >= 8)
        {
            fixed (float* rePtr = re)
            fixed (float* imPtr = im)
            {
                int off = 0;
                for (int len = 2; len <= n; len <<= 1)
                {
                    int half = len >> 1;

                    // k == 0: twiddle is (1, 0)
                    for (int p0 = 0; p0 < n; p0 += len)
                    {
                        float* pAr = rePtr + p0 * lb;
                        float* pAi = imPtr + p0 * lb;
                        float* pBr = rePtr + (p0 + half) * lb;
                        float* pBi = imPtr + (p0 + half) * lb;
                        int bb = 0;
                        for (; bb + 8 <= lb; bb += 8)
                        {
                            var ar = Avx.LoadVector256(pAr + bb);
                            var ai = Avx.LoadVector256(pAi + bb);
                            var br = Avx.LoadVector256(pBr + bb);
                            var bi = Avx.LoadVector256(pBi + bb);
                            Avx.Store(pAr + bb, Avx.Add(ar, br));
                            Avx.Store(pAi + bb, Avx.Add(ai, bi));
                            Avx.Store(pBr + bb, Avx.Subtract(ar, br));
                            Avx.Store(pBi + bb, Avx.Subtract(ai, bi));
                        }
                        for (; bb < lb; bb++)
                        {
                            float ar = pAr[bb], ai = pAi[bb];
                            float br = pBr[bb], bi = pBi[bb];
                            pAr[bb] = ar + br; pAi[bb] = ai + bi;
                            pBr[bb] = ar - br; pBi[bb] = ai - bi;
                        }
                    }

                    for (int k = 1; k < half; k++)
                    {
                        float wrS = twR[off + k], wiS = twI[off + k];
                        var wr = Vector256.Create(wrS);
                        var wi = Vector256.Create(wiS);
                        for (int p0 = 0; p0 < n; p0 += len)
                        {
                            float* pAr = rePtr + (p0 + k) * lb;
                            float* pAi = imPtr + (p0 + k) * lb;
                            float* pBr = rePtr + (p0 + k + half) * lb;
                            float* pBi = imPtr + (p0 + k + half) * lb;
                            int bb = 0;
                            for (; bb + 8 <= lb; bb += 8)
                            {
                                var ar = Avx.LoadVector256(pAr + bb);
                                var ai = Avx.LoadVector256(pAi + bb);
                                var br = Avx.LoadVector256(pBr + bb);
                                var bi = Avx.LoadVector256(pBi + bb);
                                var tr = Fma.MultiplySubtract(wr, br, Avx.Multiply(wi, bi));
                                var ti = Fma.MultiplyAdd(wr, bi, Avx.Multiply(wi, br));
                                Avx.Store(pAr + bb, Avx.Add(ar, tr));
                                Avx.Store(pAi + bb, Avx.Add(ai, ti));
                                Avx.Store(pBr + bb, Avx.Subtract(ar, tr));
                                Avx.Store(pBi + bb, Avx.Subtract(ai, ti));
                            }
                            for (; bb < lb; bb++)
                            {
                                float ar = pAr[bb], ai = pAi[bb];
                                float br = pBr[bb], bi = pBi[bb];
                                float tr = wrS * br - wiS * bi;
                                float ti = wrS * bi + wiS * br;
                                pAr[bb] = ar + tr; pAi[bb] = ai + ti;
                                pBr[bb] = ar - tr; pBi[bb] = ai - ti;
                            }
                        }
                    }
                    off += half;
                }
            }
            return;
        }
#endif
        int W = SVec.Count;
        int offS = 0;
        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;

            for (int p0 = 0; p0 < n; p0 += len)
            {
                int baseA = p0 * lb;
                int baseB = (p0 + half) * lb;
                int bb = 0;
                for (; bb + W <= lb; bb += W)
                {
                    var ar = new SVec(re, baseA + bb);
                    var ai = new SVec(im, baseA + bb);
                    var br = new SVec(re, baseB + bb);
                    var bi = new SVec(im, baseB + bb);
                    (ar + br).CopyTo(re, baseA + bb);
                    (ai + bi).CopyTo(im, baseA + bb);
                    (ar - br).CopyTo(re, baseB + bb);
                    (ai - bi).CopyTo(im, baseB + bb);
                }
                for (; bb < lb; bb++)
                {
                    float ar = re[baseA + bb], ai = im[baseA + bb];
                    float br = re[baseB + bb], bi = im[baseB + bb];
                    re[baseA + bb] = ar + br; im[baseA + bb] = ai + bi;
                    re[baseB + bb] = ar - br; im[baseB + bb] = ai - bi;
                }
            }

            for (int k = 1; k < half; k++)
            {
                float wrS = twR[offS + k], wiS = twI[offS + k];
                var wr = new SVec(wrS);
                var wi = new SVec(wiS);
                for (int p0 = 0; p0 < n; p0 += len)
                {
                    int baseA = (p0 + k) * lb;
                    int baseB = (p0 + k + half) * lb;
                    int bb = 0;
                    for (; bb + W <= lb; bb += W)
                    {
                        var ar = new SVec(re, baseA + bb);
                        var ai = new SVec(im, baseA + bb);
                        var br = new SVec(re, baseB + bb);
                        var bi = new SVec(im, baseB + bb);
                        var tr = wr * br - wi * bi;
                        var ti = wr * bi + wi * br;
                        (ar + tr).CopyTo(re, baseA + bb);
                        (ai + ti).CopyTo(im, baseA + bb);
                        (ar - tr).CopyTo(re, baseB + bb);
                        (ai - ti).CopyTo(im, baseB + bb);
                    }
                    for (; bb < lb; bb++)
                    {
                        float ar = re[baseA + bb], ai = im[baseA + bb];
                        float br = re[baseB + bb], bi = im[baseB + bb];
                        float tr = wrS * br - wiS * bi;
                        float ti = wrS * bi + wiS * br;
                        re[baseA + bb] = ar + tr; im[baseA + bb] = ai + ti;
                        re[baseB + bb] = ar - tr; im[baseB + bb] = ai - ti;
                    }
                }
            }
            offS += half;
        }
    }

    /// <summary>
    /// Float-native, batch-vectorized 1D real-to-complex FFT (RFFT) using the
    /// half-size N/2 packing trick for power-of-two <paramref name="n"/> &gt;= 2.
    /// </summary>
    public static bool TryRealForward(
        [AiDotNet.Tensors.Helpers.ReadOnlyOperand] float[] inData, int inStride,
        float[] outData, int outStride,
        int batch, int nIn, int n, FftNorm norm)
    {
        if (n < 2 || !IsPowerOfTwo(n)) return false;
        if (batch <= 0) return true;

        int m = n >> 1;
        var (brevM, twRM, twIM) = GetTables(m, inverse: false);
        var (_, twRN, twIN) = GetTables(n, inverse: false);
        int unpackTwOff = m - 1;

        float scale = norm switch
        {
            FftNorm.Backward => 1f,
            FftNorm.Forward => 1f / n,
            FftNorm.Ortho => (float)(1.0 / Math.Sqrt(n)),
            _ => throw new ArgumentOutOfRangeException(nameof(norm), norm, "Unknown FFT normalization mode."),
        };

        int W = SVec.Count;
        int copyR = Math.Min(nIn, n);
        int procs = Math.Max(1, AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
        int minChunk = Math.Max(W, 8);
        int maxChunksByWork = (int)Math.Max(1L, ((long)batch * n) / ParallelWorkThreshold);
        int maxChunksByBatch = Math.Max(1, batch / minChunk);
        int numChunks = Math.Min(procs, Math.Min(maxChunksByWork, maxChunksByBatch));
        int chunk = (batch + numChunks - 1) / numChunks;

        if (numChunks <= 1)
        {
            RealForwardChunk(inData, inStride, outData, outStride, 0, batch, copyR, m, scale, brevM, twRM, twIM, twRN, twIN, unpackTwOff);
            return true;
        }

        AiDotNet.Tensors.Helpers.CpuParallelSettings.LightweightParallel(numChunks, c =>
        {
            int b0 = c * chunk;
            int b1 = Math.Min(batch, b0 + chunk);
            int lb = b1 - b0;
            if (lb <= 0) return;
            RealForwardChunk(inData, inStride, outData, outStride, b0, lb, copyR, m, scale, brevM, twRM, twIM, twRN, twIN, unpackTwOff);
        });
        return true;
    }

    private static void RealForwardChunk(
        [AiDotNet.Tensors.Helpers.ReadOnlyOperand] float[] inData, int inStride,
        float[] outData, int outStride,
        int b0, int lb, int copyR, int m, float scale,
        int[] brevM, float[] twRM, float[] twIM,
        float[] twRN, float[] twIN, int unpackTwOff)
    {
        var pool = ArrayPool<float>.Shared;
        float[] re = pool.Rent(m * lb);
        float[] im = pool.Rent(m * lb);
        try
        {
            int n = m << 1;
            if (copyR < n)
            {
                Array.Clear(re, 0, m * lb);
                Array.Clear(im, 0, m * lb);
            }

            // Pack real x[2k], x[2k+1] into bit-reversed SoA planes of length m.
            int fullPairs = copyR >> 1;
            bool hasOddTail = (copyR & 1) != 0;
            for (int bb = 0; bb < lb; bb++)
            {
                int inBase = (b0 + bb) * inStride;
                for (int k = 0; k < fullPairs; k++)
                {
                    int j = brevM[k] * lb + bb;
                    re[j] = inData[inBase + 2 * k];
                    im[j] = inData[inBase + 2 * k + 1];
                }
                if (hasOddTail)
                {
                    int j = brevM[fullPairs] * lb + bb;
                    re[j] = inData[inBase + 2 * fullPairs];
                }
            }

            // Length-m (N/2) complex FFT across the lb batch lanes.
            RunRadix2Stages(re, im, lb, m, twRM, twIM);

            // Unpack Z[0..m-1] -> X[0..m] (interleaved in outData).
            int halfM = m >> 1;
            for (int bb = 0; bb < lb; bb++)
            {
                int outBase = (b0 + bb) * outStride;
                float z0r = re[bb];
                float z0i = im[bb];
                outData[outBase] = z0r * scale + z0i * scale;
                outData[outBase + 1] = 0f;
                outData[outBase + 2 * m] = z0r * scale - z0i * scale;
                outData[outBase + 2 * m + 1] = 0f;

                if (halfM > 0)
                {
                    int midIdx = halfM * lb + bb;
                    outData[outBase + 2 * halfM] = re[midIdx] * scale;
                    outData[outBase + 2 * halfM + 1] = -im[midIdx] * scale;
                }
            }

            float halfScale = 0.5f * scale;
            for (int k = 1; k < halfM; k++)
            {
                int mk = m - k;
                float wr = twRN[unpackTwOff + k];
                float wi = twIN[unpackTwOff + k];
                int baseK = k * lb;
                int baseMK = mk * lb;
                for (int bb = 0; bb < lb; bb++)
                {
                    float zkr = re[baseK + bb], zki = im[baseK + bb];
                    float zmkr = re[baseMK + bb], zmki = im[baseMK + bb];

                    float eRe = zkr + zmkr;
                    float eIm = zki - zmki;
                    float oRe = zki + zmki;
                    float oIm = zmkr - zkr;

                    float tRe = wr * oRe - wi * oIm;
                    float tIm = wr * oIm + wi * oRe;

                    int outBase = (b0 + bb) * outStride;
                    outData[outBase + 2 * k] = eRe * halfScale + tRe * halfScale;
                    outData[outBase + 2 * k + 1] = eIm * halfScale + tIm * halfScale;
                    outData[outBase + 2 * mk] = eRe * halfScale - tRe * halfScale;
                    outData[outBase + 2 * mk + 1] = tIm * halfScale - eIm * halfScale;
                }
            }
        }
        finally
        {
            pool.Return(re);
            pool.Return(im);
        }
    }

    /// <summary>
    /// Float-native, batch-vectorized 1D complex-to-real inverse FFT (IRFFT)
    /// using the half-size N/2 packing trick for power-of-two <paramref name="n"/> &gt;= 2.
    /// </summary>
    public static bool TryRealInverse(
        [AiDotNet.Tensors.Helpers.ReadOnlyOperand] float[] inData, int inStride,
        float[] outData, int outStride,
        int batch, int kIn, int n, FftNorm norm)
    {
        if (n < 2 || !IsPowerOfTwo(n)) return false;
        if (batch <= 0) return true;

        int m = n >> 1;
        var (brevM, twRM, twIM) = GetTables(m, inverse: true);
        var (_, twRN, twIN) = GetTables(n, inverse: true);
        int packTwOff = m - 1;

        float scale = norm switch
        {
            FftNorm.Backward => 1f / m,
            FftNorm.Forward => 2f,
            FftNorm.Ortho => (float)(2.0 / Math.Sqrt(n)),
            _ => throw new ArgumentOutOfRangeException(nameof(norm), norm, "Unknown FFT normalization mode."),
        };

        int W = SVec.Count;
        int procs = Math.Max(1, AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
        int minChunk = Math.Max(W, 8);
        int maxChunksByWork = (int)Math.Max(1L, ((long)batch * n) / ParallelWorkThreshold);
        int maxChunksByBatch = Math.Max(1, batch / minChunk);
        int numChunks = Math.Min(procs, Math.Min(maxChunksByWork, maxChunksByBatch));
        int chunk = (batch + numChunks - 1) / numChunks;

        if (numChunks <= 1)
        {
            RealInverseChunk(inData, inStride, outData, outStride, 0, batch, kIn, m, scale, brevM, twRM, twIM, twRN, twIN, packTwOff);
            return true;
        }

        AiDotNet.Tensors.Helpers.CpuParallelSettings.LightweightParallel(numChunks, c =>
        {
            int b0 = c * chunk;
            int b1 = Math.Min(batch, b0 + chunk);
            int lb = b1 - b0;
            if (lb <= 0) return;
            RealInverseChunk(inData, inStride, outData, outStride, b0, lb, kIn, m, scale, brevM, twRM, twIM, twRN, twIN, packTwOff);
        });
        return true;
    }

    private static void RealInverseChunk(
        [AiDotNet.Tensors.Helpers.ReadOnlyOperand] float[] inData, int inStride,
        float[] outData, int outStride,
        int b0, int lb, int kIn, int m, float scale,
        int[] brevM, float[] twRM, float[] twIM,
        float[] twRN, float[] twIN, int packTwOff)
    {
        var pool = ArrayPool<float>.Shared;
        float[] re = pool.Rent(m * lb);
        float[] im = pool.Rent(m * lb);
        try
        {
            int halfM = m >> 1;
            int b0Idx = brevM[0] * lb;
            for (int bb = 0; bb < lb; bb++)
            {
                int inBase = (b0 + bb) * inStride;
                float x0r = kIn > 0 ? inData[inBase] : 0f;
                float xmr = m < kIn ? inData[inBase + 2 * m] : 0f;
                re[b0Idx + bb] = 0.5f * (x0r + xmr);
                im[b0Idx + bb] = 0.5f * (x0r - xmr);

                if (halfM > 0)
                {
                    int bMidIdx = brevM[halfM] * lb + bb;
                    if (halfM < kIn)
                    {
                        re[bMidIdx] = inData[inBase + 2 * halfM];
                        im[bMidIdx] = -inData[inBase + 2 * halfM + 1];
                    }
                    else
                    {
                        re[bMidIdx] = 0f;
                        im[bMidIdx] = 0f;
                    }
                }
            }

            for (int k = 1; k < halfM; k++)
            {
                int mk = m - k;
                float wr = twRN[packTwOff + k];
                float wi = twIN[packTwOff + k];
                int bkIdx = brevM[k] * lb;
                int bmkIdx = brevM[mk] * lb;
                bool hasK = k < kIn;
                bool hasMK = mk < kIn;
                for (int bb = 0; bb < lb; bb++)
                {
                    int inBase = (b0 + bb) * inStride;
                    float xkr = hasK ? inData[inBase + 2 * k] : 0f;
                    float xki = hasK ? inData[inBase + 2 * k + 1] : 0f;
                    float xmkr = hasMK ? inData[inBase + 2 * mk] : 0f;
                    float xmki = hasMK ? inData[inBase + 2 * mk + 1] : 0f;

                    float eRe = 0.5f * (xkr + xmkr);
                    float eIm = 0.5f * (xki - xmki);
                    float dRe = 0.5f * (xkr - xmkr);
                    float dIm = 0.5f * (xki + xmki);

                    float oRe = wr * dRe - wi * dIm;
                    float oIm = wr * dIm + wi * dRe;

                    re[bkIdx + bb] = eRe - oIm;
                    im[bkIdx + bb] = eIm + oRe;
                    re[bmkIdx + bb] = eRe + oIm;
                    im[bmkIdx + bb] = oRe - eIm;
                }
            }

            // Length-m (N/2) inverse complex FFT across the lb batch lanes.
            RunRadix2Stages(re, im, lb, m, twRM, twIM);

            // Transpose out to real output [batch, 2*m].
            for (int bb = 0; bb < lb; bb++)
            {
                int outBase = (b0 + bb) * outStride;
                for (int k = 0; k < m; k++)
                {
                    int idx = k * lb + bb;
                    outData[outBase + 2 * k] = re[idx] * scale;
                    outData[outBase + 2 * k + 1] = im[idx] * scale;
                }
            }
        }
        finally
        {
            pool.Return(re);
            pool.Return(im);
        }
    }

    /// <summary>
    /// Float-native, batch-and-frame-vectorized forward STFT for power-of-two
    /// <paramref name="nFft"/> &gt;= 2. Parallelizes across all <c>batch * nFrames</c>
    /// frames, uses half-size N/2 real FFT with SIMD across frames, and writes
    /// sequentially along the frame axis to <paramref name="outData"/>.
    /// </summary>
    public static bool TryStftForward(
        [AiDotNet.Tensors.Helpers.ReadOnlyOperand] float[] inData, int sigLen, float[] winPadded, float[] outData,
        int batch, int nFft, int hop, int nFrames, int nFreqs,
        bool center, PadMode padMode, float frameScale, bool onesided)
    {
        if (nFft < 2 || !IsPowerOfTwo(nFft)) return false;
        if (batch <= 0 || nFrames <= 0) return true;

        int m = nFft >> 1;
        var (brevM, twRM, twIM) = GetTables(m, inverse: false);
        var (_, twRN, twIN) = GetTables(nFft, inverse: false);
        int unpackTwOff = m - 1;
        int padAmt = center ? (nFft >> 1) : 0;
        int paddedLen = sigLen + 2 * padAmt;
        int totalFrames = batch * nFrames;

        int W = SVec.Count;
        int procs = Math.Max(1, AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
        int minChunk = Math.Max(W, 8);
        int maxChunksByWork = (int)Math.Max(1L, ((long)totalFrames * nFft) / ParallelWorkThreshold);
        int maxChunksByFrames = Math.Max(1, totalFrames / minChunk);
        int numChunks = Math.Min(procs, Math.Min(maxChunksByWork, maxChunksByFrames));
        int chunk = (totalFrames + numChunks - 1) / numChunks;

        if (numChunks <= 1)
        {
            StftForwardChunk(inData, sigLen, winPadded, outData, 0, totalFrames, nFft, hop, nFrames, nFreqs,
                padAmt, paddedLen, padMode, frameScale, onesided, m, brevM, twRM, twIM, twRN, twIN, unpackTwOff);
            return true;
        }

        AiDotNet.Tensors.Helpers.CpuParallelSettings.LightweightParallel(numChunks, c =>
        {
            int g0 = c * chunk;
            int g1 = Math.Min(totalFrames, g0 + chunk);
            int lb = g1 - g0;
            if (lb <= 0) return;
            StftForwardChunk(inData, sigLen, winPadded, outData, g0, lb, nFft, hop, nFrames, nFreqs,
                padAmt, paddedLen, padMode, frameScale, onesided, m, brevM, twRM, twIM, twRN, twIN, unpackTwOff);
        });
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ReadPaddedSample([AiDotNet.Tensors.Helpers.ReadOnlyOperand] float[] inData, int srcBase, int sigLen, int idx, int padAmt, int paddedLen, PadMode padMode)
    {
        if (sigLen == 0 || idx < 0 || idx >= paddedLen) return 0f;
        int rel = idx - padAmt;
        if ((uint)rel < (uint)sigLen) return inData[srcBase + rel];
        switch (padMode)
        {
            case PadMode.Constant:
                return 0f;
            case PadMode.Replicate:
                return rel < 0 ? inData[srcBase] : inData[srcBase + sigLen - 1];
            case PadMode.Reflect:
                if (rel < 0)
                {
                    int d = -rel;
                    return inData[srcBase + Math.Min(d, sigLen - 1)];
                }
                else
                {
                    int i = rel - sigLen;
                    return inData[srcBase + Math.Max(0, sigLen - 2 - i)];
                }
            default:
                throw new ArgumentOutOfRangeException(nameof(padMode), padMode, "Unknown STFT padding mode.");
        }
    }

    private static void StftForwardChunk(
        [AiDotNet.Tensors.Helpers.ReadOnlyOperand] float[] inData, int sigLen, float[] winPadded, float[] outData,
        int g0, int lb, int nFft, int hop, int nFrames, int nFreqs,
        int padAmt, int paddedLen, PadMode padMode, float frameScale, bool onesided,
        int m, int[] brevM, float[] twRM, float[] twIM,
        float[] twRN, float[] twIN, int unpackTwOff)
    {
        var pool = ArrayPool<float>.Shared;
        float[] re = pool.Rent(m * lb);
        float[] im = pool.Rent(m * lb);
        try
        {
            // Window + pack each frame directly into bit-reversed SoA planes of length m.
            for (int bb = 0; bb < lb; bb++)
            {
                int g = g0 + bb;
                int b = g / nFrames;
                int f = g - b * nFrames;
                int srcBase = b * sigLen;
                int frameStart = f * hop;
                bool interior = sigLen > 0 && frameStart >= padAmt && (frameStart + nFft) <= (padAmt + sigLen);

                if (interior)
                {
                    int inOff = srcBase + (frameStart - padAmt);
                    for (int k = 0; k < m; k++)
                    {
                        int j = brevM[k] * lb + bb;
                        re[j] = inData[inOff + 2 * k] * winPadded[2 * k];
                        im[j] = inData[inOff + 2 * k + 1] * winPadded[2 * k + 1];
                    }
                }
                else
                {
                    for (int k = 0; k < m; k++)
                    {
                        int j = brevM[k] * lb + bb;
                        float x0 = ReadPaddedSample(inData, srcBase, sigLen, frameStart + 2 * k, padAmt, paddedLen, padMode);
                        float x1 = ReadPaddedSample(inData, srcBase, sigLen, frameStart + 2 * k + 1, padAmt, paddedLen, padMode);
                        re[j] = x0 * winPadded[2 * k];
                        im[j] = x1 * winPadded[2 * k + 1];
                    }
                }
            }

            // Length-m (N/2) complex FFT across the lb frames in SIMD.
            RunRadix2Stages(re, im, lb, m, twRM, twIM);

            // Unpack Z[0..m-1] -> X[0..nFreqs-1] and write sequentially along frames.
            int freqStride = 2 * nFrames;
            int batchStride = nFreqs * freqStride;
            int halfM = m >> 1;

            // DC (k = 0), Nyquist (k = m), and mid (k = m/2)
            for (int bb = 0; bb < lb; bb++)
            {
                int g = g0 + bb;
                int b = g / nFrames;
                int f = g - b * nFrames;
                int colBase = b * batchStride + 2 * f;

                float z0r = re[bb];
                float z0i = im[bb];
                outData[colBase] = (z0r + z0i) * frameScale;
                outData[colBase + 1] = 0f;

                int nyqOff = colBase + m * freqStride;
                outData[nyqOff] = (z0r - z0i) * frameScale;
                outData[nyqOff + 1] = 0f;

                if (halfM > 0)
                {
                    int midIdx = halfM * lb + bb;
                    float mr = re[midIdx] * frameScale;
                    float mi = -im[midIdx] * frameScale;
                    int midOff = colBase + halfM * freqStride;
                    outData[midOff] = mr;
                    outData[midOff + 1] = mi;
                    if (!onesided)
                    {
                        int mirOff = colBase + (nFft - halfM) * freqStride;
                        outData[mirOff] = mr;
                        outData[mirOff + 1] = -mi;
                    }
                }
            }

            float halfScale = 0.5f * frameScale;
            for (int k = 1; k < halfM; k++)
            {
                int mk = m - k;
                float wr = twRN[unpackTwOff + k];
                float wi = twIN[unpackTwOff + k];
                int baseK = k * lb;
                int baseMK = mk * lb;
                for (int bb = 0; bb < lb; bb++)
                {
                    float zkr = re[baseK + bb], zki = im[baseK + bb];
                    float zmkr = re[baseMK + bb], zmki = im[baseMK + bb];

                    float eRe = zkr + zmkr;
                    float eIm = zki - zmki;
                    float oRe = zki + zmki;
                    float oIm = zmkr - zkr;

                    float tRe = wr * oRe - wi * oIm;
                    float tIm = wr * oIm + wi * oRe;

                    float xkRe = (eRe + tRe) * halfScale;
                    float xkIm = (eIm + tIm) * halfScale;
                    float xmkRe = (eRe - tRe) * halfScale;
                    float xmkIm = (tIm - eIm) * halfScale;

                    int g = g0 + bb;
                    int b = g / nFrames;
                    int f = g - b * nFrames;
                    int colBase = b * batchStride + 2 * f;

                    int offK = colBase + k * freqStride;
                    outData[offK] = xkRe;
                    outData[offK + 1] = xkIm;

                    int offMK = colBase + mk * freqStride;
                    outData[offMK] = xmkRe;
                    outData[offMK + 1] = xmkIm;

                    if (!onesided)
                    {
                        int offNegK = colBase + (nFft - k) * freqStride;
                        outData[offNegK] = xkRe;
                        outData[offNegK + 1] = -xkIm;

                        int offNegMK = colBase + (nFft - mk) * freqStride;
                        outData[offNegMK] = xmkRe;
                        outData[offNegMK + 1] = -xmkIm;
                    }
                }
            }
        }
        finally
        {
            pool.Return(re);
            pool.Return(im);
        }
    }
}
