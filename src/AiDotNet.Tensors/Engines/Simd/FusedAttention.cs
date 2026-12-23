using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// Flash Attention: tiled fused attention kernel using AVX2/FMA SIMD.
/// O = softmax(Q @ K^T / sqrt(d)) @ V without materializing the full N×N attention matrix.
///
/// Standard attention: O(N^2) memory, 4 separate kernels.
/// Flash Attention: O(N) memory, single tiled pass with online softmax.
///
/// SIMD optimization:
/// - Score tile: AVX2 FMA dot products (8 floats at a time)
/// - Online softmax: AVX2 FastExp256 + vectorized max/sum reduction
/// - V accumulation: AVX2 FMA multiply-add
///
/// Tile sizes tuned for L1 cache (32KB): Br=32 queries, Bc=32 keys.
/// Each tile is Br*Bc*4 = 4KB, fits comfortably in L1 with room for K/V tiles.
/// </summary>
internal static class FusedAttention
{
    private const int DefaultBr = 32;  // Query tile — tuned for L1
    private const int DefaultBc = 32;  // Key tile — tuned for L1

    // Thread-local work buffers to avoid per-call allocation in compiled plans
    [ThreadStatic] private static float[]? _tlRowMax;
    [ThreadStatic] private static float[]? _tlRowSum;
    [ThreadStatic] private static float[]? _tlScores;
    [ThreadStatic] private static float[]? _tlDecodeQScaled;
    [ThreadStatic] private static float[]? _tlDecodeAcc;

    private const int DecodeTileK = 64;
    private const int DecodeStackLimit = 512;

    /// <summary>
    /// Flash Attention forward: O = softmax(Q @ K^T * scale) @ V. Values are <paramref name="valueDim"/> wide,
    /// or as wide as the keys when it is null.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void FlashAttentionForward(
        [ReadOnlyOperand] float[] q, [ReadOnlyOperand] float[] k, [ReadOnlyOperand] float[] v, float[] output,
        int seqQ, int seqK, int headDim,
        float scale, bool isCausal = false, int? valueDim = null)
    {
        int valueWidth = valueDim ?? headDim;
        int br = Math.Min(DefaultBr, seqQ);
        int bc = Math.Min(DefaultBc, seqK);

        // Reuse thread-local work buffers to avoid per-call allocation
        var rowMax = _tlRowMax;
        if (rowMax is null || rowMax.Length < br) _tlRowMax = rowMax = new float[br];
        var rowSum = _tlRowSum;
        if (rowSum is null || rowSum.Length < br) _tlRowSum = rowSum = new float[br];
        var localScores = _tlScores;
        if (localScores is null || localScores.Length < br * bc) _tlScores = localScores = new float[br * bc];

        Array.Clear(output, 0, seqQ * valueWidth);

        fixed (float* pQ = q, pK = k, pV = v, pO = output, pScores = localScores,
               pRowMax = rowMax, pRowSum = rowSum)
        {
            for (int qi = 0; qi < seqQ; qi += br)
            {
                int actualBr = Math.Min(br, seqQ - qi);

                for (int r = 0; r < actualBr; r++)
                {
                    pRowMax[r] = float.NegativeInfinity;
                    pRowSum[r] = 0f;
                }

                for (int kj = 0; kj < seqK; kj += bc)
                {
                    int actualBc = Math.Min(bc, seqK - kj);

                    // Step 1: Score tile — Q_tile @ K_tile^T with AVX2 FMA
                    ComputeScoreTileSimd(pQ, pK, pScores, qi, kj, actualBr, actualBc, headDim, scale);

                    if (isCausal)
                        ApplyCausalMask(pScores, qi, kj, actualBr, actualBc);

                    // Step 2: Online softmax + V accumulation with AVX2
                    OnlineSoftmaxAndAccumulate(
                        pScores, pV, pO, pRowMax, pRowSum,
                        qi, kj, actualBr, actualBc, valueWidth);
                }

                // Step 3: Normalize output by row sum
                NormalizeOutput(pO, pRowSum, qi, actualBr, valueWidth);
            }
        }
    }

    /// <summary>AVX2 FMA dot product for score tile computation.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void ComputeScoreTileSimd(
        [ReadOnlyOperand] float* q, [ReadOnlyOperand] float* k, float* scores,
        int qi, int kj, int br, int bc, int headDim, float scale)
    {
        for (int r = 0; r < br; r++)
        {
            float* qRow = q + (qi + r) * headDim;
            for (int c = 0; c < bc; c++)
            {
                float* kRow = k + (kj + c) * headDim;
                float dot = DotProductSimd(qRow, kRow, headDim);
                scores[r * bc + c] = dot * scale;
            }
        }
    }

    /// <summary>AVX2 FMA vectorized dot product — 8 floats per cycle.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe float DotProductSimd([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, int length)
    {
        float sum = 0f;
        int i = 0;

#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 32)
        {
            // 4x unrolled AVX2 FMA accumulation for maximum throughput
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;

            int simdLength = length & ~31;
            for (; i < simdLength; i += 32)
            {
                acc0 = Fma.MultiplyAdd(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), acc0);
                acc1 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8), acc1);
                acc2 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16), acc2);
                acc3 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24), acc3);
            }

            // Reduce 4 accumulators and horizontal sum via SimdKernels helper
            acc0 = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));
            sum = SimdKernels.HorizontalSum(acc0);
        }
        else if (Fma.IsSupported && length >= 8)
        {
            var acc = Vector256<float>.Zero;
            int simdLength = length & ~7;
            for (; i < simdLength; i += 8)
                acc = Fma.MultiplyAdd(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), acc);

            sum = SimdKernels.HorizontalSum(acc);
        }
#endif

        // Scalar tail
        for (; i < length; i++)
            sum += a[i] * b[i];

        return sum;
    }

    /// <summary>Online softmax with AVX2 exp + V accumulation via FMA.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void OnlineSoftmaxAndAccumulate(
        float* scores, [ReadOnlyOperand] float* v, float* output,
        float* rowMax, float* rowSum,
        int qi, int kj, int br, int bc, int headDim)
    {
        for (int r = 0; r < br; r++)
        {
            int globalRow = qi + r;
            float* scoreRow = scores + r * bc;
            float* oRow = output + globalRow * headDim;

            // Find local row max
            float localMax = float.NegativeInfinity;
            for (int cm = 0; cm < bc; cm++)
                if (scoreRow[cm] > localMax) localMax = scoreRow[cm];

            // Update global max and compute rescale factor
            float prevMax = rowMax[r];
            float newMax = Math.Max(prevMax, localMax);
            rowMax[r] = newMax;

            float rescale = prevMax == float.NegativeInfinity ? 0f : MathF.Exp(prevMax - newMax);

            // Rescale previous output with AVX2
            if (rescale > 0f && rescale < 1f)
            {
                RescaleRowSimd(oRow, rescale, headDim);
                rowSum[r] *= rescale;
            }

            // Vectorized exp computation for all columns at once
            float localSum = 0f;

            // Batch exp: compute exp(score[c] - max) for all c using AVX2 FastExp256
            int c = 0;
#if NET5_0_OR_GREATER
            // FastExp256 also runs Avx2.Add / Avx2.ShiftLeftLogical, so FMA alone (AVX+FMA3 without AVX2) is not enough.
            if (Avx2.IsSupported && Fma.IsSupported && bc >= 8)
            {
                var vNewMax = Vector256.Create(newMax);
                var vLocalSum = Vector256<float>.Zero;
                int simdBc = bc & ~7;
                // Pre-compute all exp values into scores (in-place)
                for (; c < simdBc; c += 8)
                {
                    var s = Avx.Subtract(Avx.LoadVector256(scoreRow + c), vNewMax);
                    var expS = SimdKernels.FastExp256(s);
                    Avx.Store(scoreRow + c, expS);
                    vLocalSum = Avx.Add(vLocalSum, expS);
                }
                localSum = SimdKernels.HorizontalSum(vLocalSum);
            }
#endif
            for (; c < bc; c++)
            {
                float expVal = MathF.Exp(scoreRow[c] - newMax);
                scoreRow[c] = expVal;
                localSum += expVal;
            }

            // Accumulate O += exp_weights @ V (each column has different weight)
            for (c = 0; c < bc; c++)
            {
                float expVal = scoreRow[c];
                float* vRow = v + (kj + c) * headDim;
                AccumulateRowSimd(oRow, vRow, expVal, headDim);
            }

            rowSum[r] += localSum;
        }
    }

    /// <summary>AVX2 row rescale: row[i] *= scale</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void RescaleRowSimd(float* row, float scale, int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && length >= 8)
        {
            var vScale = Vector256.Create(scale);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
                Avx.Store(row + i, Avx.Multiply(Avx.LoadVector256(row + i), vScale));
        }
#endif
        for (; i < length; i++)
            row[i] *= scale;
    }

    /// <summary>AVX2 FMA row accumulate: dst[i] += weight * src[i]</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void AccumulateRowSimd(float* dst, [ReadOnlyOperand] float* src, float weight, int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vWeight = Vector256.Create(weight);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
                Avx.Store(dst + i, Fma.MultiplyAdd(vWeight, Avx.LoadVector256(src + i), Avx.LoadVector256(dst + i)));
        }
#endif
        for (; i < length; i++)
            dst[i] += weight * src[i];
    }

    /// <summary>Normalize output rows by their softmax sum.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void NormalizeOutput(float* output, float* rowSum, int qi, int br, int headDim)
    {
        for (int r = 0; r < br; r++)
        {
            float invSum = rowSum[r] > 0f ? 1f / rowSum[r] : 0f;
            float* oRow = output + (qi + r) * headDim;
            RescaleRowSimd(oRow, invSum, headDim);
        }
    }

    /// <summary>Apply causal mask: scores[r,c] = -inf where qi+r < kj+c</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void ApplyCausalMask(float* scores, int qi, int kj, int br, int bc)
    {
        for (int r = 0; r < br; r++)
            for (int c = 0; c < bc; c++)
                if (qi + r < kj + c)
                    scores[r * bc + c] = float.NegativeInfinity;
    }

    /// <summary>
    /// Batched Flash Attention: processes multiple batch*head combinations in parallel.
    /// Q, K, V are [batchHeads, seq, headDim].
    /// </summary>
    internal static void BatchedFlashAttention(
        [ReadOnlyOperand] float[] q, [ReadOnlyOperand] float[] k, [ReadOnlyOperand] float[] v, float[] output,
        int batchHeads, int seqQ, int seqK, int headDim,
        float scale, bool isCausal = false)
    {
        // Note: previous implementation Array.Copy'd each batch slice into
        // fresh scratch buffers — 5× the actual data movement for no reason.
        // FlashAttentionForward operates on float[] but only reads/writes
        // the first (stride)-many elements, so we can use ArraySegment-like
        // offset semantics by... actually, the simplest fix is to compute
        // offsets and call a new Forward overload that accepts pointers
        // directly. Done inline here to keep the change minimal.
        int qStride = seqQ * headDim;
        int kStride = seqK * headDim;

        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, batchHeads,
            (long)batchHeads * seqQ * seqK * headDim, bh =>
        {
            int qOffset = bh * qStride;
            int kOffset = bh * kStride;
            unsafe
            {
                fixed (float* pQ = q, pK = k, pV = v, pO = output)
                {
                    FlashAttentionForwardPtr(
                        pQ + qOffset, pK + kOffset, pV + kOffset, pO + qOffset,
                        seqQ, seqK, headDim, scale, isCausal);
                }
            }
        });
    }

    /// <summary>
    /// Pointer-based FlashAttentionForward for per-batch-head dispatch.
    /// Same algorithm as the array-based form but skips the array
    /// allocations for scratch buffers (uses thread-local).
    /// </summary>
    [MethodImpl(Hot)]
    internal static unsafe void FlashAttentionForwardPtr(
        [ReadOnlyOperand] float* pQ, [ReadOnlyOperand] float* pK, [ReadOnlyOperand] float* pV, float* pO,
        int seqQ, int seqK, int headDim,
        float scale, bool isCausal = false)
    {
        int br = Math.Min(DefaultBr, seqQ);
        int bc = Math.Min(DefaultBc, seqK);

        var rowMax = _tlRowMax;
        if (rowMax is null || rowMax.Length < br) _tlRowMax = rowMax = new float[br];
        var rowSum = _tlRowSum;
        if (rowSum is null || rowSum.Length < br) _tlRowSum = rowSum = new float[br];
        var localScores = _tlScores;
        if (localScores is null || localScores.Length < br * bc) _tlScores = localScores = new float[br * bc];

        // Clear output for this batch-head
        for (int i = 0; i < seqQ * headDim; i++) pO[i] = 0f;

        fixed (float* pScores = localScores, pRowMax = rowMax, pRowSum = rowSum)
        {
            for (int qi = 0; qi < seqQ; qi += br)
            {
                int actualBr = Math.Min(br, seqQ - qi);
                for (int r = 0; r < actualBr; r++)
                {
                    pRowMax[r] = float.NegativeInfinity;
                    pRowSum[r] = 0f;
                }

                for (int kj = 0; kj < seqK; kj += bc)
                {
                    int actualBc = Math.Min(bc, seqK - kj);
                    ComputeScoreTileSimd(pQ, pK, pScores, qi, kj, actualBr, actualBc, headDim, scale);
                    if (isCausal)
                        ApplyCausalMask(pScores, qi, kj, actualBr, actualBc);
                    OnlineSoftmaxAndAccumulate(
                        pScores, pV, pO, pRowMax, pRowSum,
                        qi, kj, actualBr, actualBc, headDim);
                }
                NormalizeOutput(pO, pRowSum, qi, actualBr, headDim);
            }
        }
    }

    /// <summary>
    /// Zero-allocation online-softmax Flash-Decoding GQA kernel for single-token decode (<c>seqQ == 1</c>).
    /// Computes <c>O[b, qh, 0, :] = softmax(f(scale * q[b, qh, 0, :] @ K[b, kvh, 0:keyLimit, :]^T)) @ V[b, kvh, 0:keyLimit, :]</c>
    /// directly over strided Q/K/V buffers with <c>kvh = qh / (numQHeads / numKVHeads)</c>, without
    /// repeating KV heads, transposing K, or materializing any <c>[B, H, 1, S_kv]</c> score/weight matrix.
    /// </summary>
    [MethodImpl(Hot)]
    internal static unsafe void FlashDecodeGqaFloat(
        [ReadOnlyOperand] float[] qData, int qOffset, int qBatchStride, int qHeadStride,
        [ReadOnlyOperand] float[] kData, int kOffset, int kBatchStride, int kHeadStride, int kRowStride,
        [ReadOnlyOperand] float[] vData, int vOffset, int vBatchStride, int vHeadStride, int vRowStride,
        float[] oData, int oOffset, int oBatchStride, int oHeadStride,
        float[]? lse, int lseOffset,
        int batch, int numQHeads, int numKVHeads, int seqK, int keyLimit,
        int headDim, int valueDim, float scale, float softcap)
    {
        int totalHeads = batch * numQHeads;
        if (totalHeads <= 0 || valueDim <= 0)
            return;

        int groupSize = numQHeads / numKVHeads;
        int clampedLimit = keyLimit < 0 ? 0 : (keyLimit > seqK ? seqK : keyLimit);
        long work = (long)totalHeads * Math.Max(1, clampedLimit) * (headDim + valueDim);

        fixed (float* pQ = qData, pK = kData, pV = vData, pO = oData, pLse = lse)
        {
            bool hasLse = lse is not null;
            if (totalHeads == 1 || AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism <= 1)
            {
                for (int bh = 0; bh < totalHeads; bh++)
                {
                    int b = bh / numQHeads;
                    int qh = bh % numQHeads;
                    int kvh = qh / groupSize;

                    float* qRow = pQ + qOffset + b * qBatchStride + qh * qHeadStride;
                    float* kHead = pK + kOffset + b * kBatchStride + kvh * kHeadStride;
                    float* vHead = pV + vOffset + b * vBatchStride + kvh * vHeadStride;
                    float* oRow = pO + oOffset + b * oBatchStride + qh * oHeadStride;
                    float* lseSlot = hasLse ? (pLse + lseOffset + bh) : null;

                    FlashDecodeHeadPtr(
                        qRow, kHead, kRowStride, vHead, vRowStride, oRow, lseSlot,
                        clampedLimit, headDim, valueDim, scale, softcap);
                }
                return;
            }

            FlashDecodeGqaFloatParallel(
                (IntPtr)pQ, qOffset, qBatchStride, qHeadStride,
                (IntPtr)pK, kOffset, kBatchStride, kHeadStride, kRowStride,
                (IntPtr)pV, vOffset, vBatchStride, vHeadStride, vRowStride,
                (IntPtr)pO, oOffset, oBatchStride, oHeadStride,
                (IntPtr)pLse, lseOffset, hasLse,
                totalHeads, numQHeads, groupSize, clampedLimit,
                headDim, valueDim, scale, softcap, work);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe void FlashDecodeGqaFloatParallel(
        [ReadOnlyOperand] IntPtr ipQ, int qOffset, int qBatchStride, int qHeadStride,
        [ReadOnlyOperand] IntPtr ipK, int kOffset, int kBatchStride, int kHeadStride, int kRowStride,
        [ReadOnlyOperand] IntPtr ipV, int vOffset, int vBatchStride, int vHeadStride, int vRowStride,
        IntPtr ipO, int oOffset, int oBatchStride, int oHeadStride,
        IntPtr ipLse, int lseOffset, bool hasLse,
        int totalHeads, int numQHeads, int groupSize, int clampedLimit,
        int headDim, int valueDim, float scale, float softcap, long work)
    {
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, totalHeads, work, bh =>
        {
            int b = bh / numQHeads;
            int qh = bh % numQHeads;
            int kvh = qh / groupSize;

            float* qRow = (float*)ipQ + qOffset + b * qBatchStride + qh * qHeadStride;
            float* kHead = (float*)ipK + kOffset + b * kBatchStride + kvh * kHeadStride;
            float* vHead = (float*)ipV + vOffset + b * vBatchStride + kvh * vHeadStride;
            float* oRow = (float*)ipO + oOffset + b * oBatchStride + qh * oHeadStride;
            float* lseSlot = hasLse ? ((float*)ipLse + lseOffset + bh) : null;

            FlashDecodeHeadPtr(
                qRow, kHead, kRowStride, vHead, vRowStride, oRow, lseSlot,
                clampedLimit, headDim, valueDim, scale, softcap);
        }, deterministicSafe: true);
    }

    [MethodImpl(Hot)]
    private static unsafe void FlashDecodeHeadPtr(
        [ReadOnlyOperand] float* qRow, [ReadOnlyOperand] float* kHead, int kRowStride,
        [ReadOnlyOperand] float* vHead, int vRowStride,
        float* oRow, float* lseSlot,
        int keyLimit, int headDim, int valueDim,
        float scale, float softcap)
    {
        if (keyLimit <= 0)
        {
            for (int d = 0; d < valueDim; d++)
                oRow[d] = 0f;
            if (lseSlot != null)
                *lseSlot = float.NegativeInfinity;
            return;
        }

        if (headDim <= DecodeStackLimit && valueDim <= DecodeStackLimit)
        {
            float* qScaled = stackalloc float[headDim];
            float* acc = stackalloc float[valueDim];
            FlashDecodeHeadCore(
                qRow, kHead, kRowStride, vHead, vRowStride, oRow, lseSlot,
                qScaled, acc, keyLimit, headDim, valueDim, scale, softcap);
        }
        else
        {
            var qBuf = _tlDecodeQScaled;
            if (qBuf is null || qBuf.Length < headDim)
                _tlDecodeQScaled = qBuf = new float[headDim];
            var aBuf = _tlDecodeAcc;
            if (aBuf is null || aBuf.Length < valueDim)
                _tlDecodeAcc = aBuf = new float[valueDim];

            fixed (float* qScaled = qBuf, acc = aBuf)
            {
                FlashDecodeHeadCore(
                    qRow, kHead, kRowStride, vHead, vRowStride, oRow, lseSlot,
                    qScaled, acc, keyLimit, headDim, valueDim, scale, softcap);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe bool TryPrescaleQuery([ReadOnlyOperand] float* qRow, float* qScaled, float scale, int headDim)
    {
        if (float.IsNaN(scale) || float.IsInfinity(scale))
            return false;
        float maxAbsQ = 0f;
        for (int d = 0; d < headDim; d++)
        {
            float a = Math.Abs(qRow[d]);
            if (a > maxAbsQ) maxAbsQ = a;
        }
        if ((double)maxAbsQ * Math.Abs((double)scale) <= (double)float.MaxValue * 0.5)
        {
            ScaleCopySimd(qRow, qScaled, scale, headDim);
            return true;
        }
        return false;
    }

    [MethodImpl(Hot)]
    private static unsafe void FlashDecodeHeadCore(
        [ReadOnlyOperand] float* qRow, [ReadOnlyOperand] float* kHead, int kRowStride,
        [ReadOnlyOperand] float* vHead, int vRowStride,
        float* oRow, float* lseSlot,
        float* qScaled, float* acc,
        int keyLimit, int headDim, int valueDim,
        float scale, float softcap)
    {
        // Pre-scale query only when max(|Q|) * |scale| cannot overflow FP32 (avoids 0 * Inf = NaN scores).
        bool postScale = !TryPrescaleQuery(qRow, qScaled, scale, headDim);
        for (int d = 0; d < valueDim; d++)
            acc[d] = 0f;

        float* scores = stackalloc float[DecodeTileK];
        float rowMax = float.NegativeInfinity;
        float rowSum = 0f;
        bool useSoftcap = softcap > 0f;

        for (int j0 = 0; j0 < keyLimit; j0 += DecodeTileK)
        {
            int cols = Math.Min(DecodeTileK, keyLimit - j0);
            float* kTile = kHead + j0 * kRowStride;

            // Step 1: 4-way register-blocked Q @ K_tile^T dot products.
            ComputeDecodeScoresSimd(postScale ? qRow : qScaled, kTile, kRowStride, scores, cols, headDim);
            if (postScale)
            {
                for (int c = 0; c < cols; c++)
                {
                    float s = scores[c];
                    scores[c] = (float.IsNaN(s) || s > 0f || s < 0f) ? s * scale : 0f;
                }
            }

            if (useSoftcap)
            {
                for (int c = 0; c < cols; c++)
                    scores[c] = softcap * TanhScalar(scores[c] / softcap);
            }

            // Step 2: Vectorized tile max.
            float blockMax = FindMaxSimd(scores, cols);
            if (float.IsNegativeInfinity(blockMax))
                continue;

            // Step 3: Normalized online softmax update (keeps acc as a convex combination of V, preventing
            // FP32 overflow even when V contains multiple equal float.MaxValue entries).
            float newMax = rowMax > blockMax ? rowMax : blockMax;
            float rescale = rowSum > 0f ? ExpScalar(rowMax - newMax) : 0f;
            float scaledPrevSum = rowSum * rescale;

            // Step 4: Vectorized exp(scores[c] - newMax) and tile sum.
            float blockSum = ExpShiftedAndSumSimd(scores, cols, newMax);
            float newRowSum = scaledPrevSum + blockSum;
            rowMax = newMax;
            rowSum = newRowSum;

            if (newRowSum > 0f)
            {
                double safeDenom = scaledPrevSum;
                for (int c = 0; c < cols; c++)
                    safeDenom += scores[c];
                float prevWeight = (float)((double)scaledPrevSum / safeDenom);
                double weightSum = prevWeight;
                for (int c = 0; c < cols; c++)
                {
                    float w = (float)((double)scores[c] / safeDenom);
                    scores[c] = w;
                    weightSum += w;
                }
                if (weightSum > 1.0)
                {
                    double shrink = 1.0 / (weightSum * (1.0 + 1e-6));
                    prevWeight = (float)(prevWeight * shrink);
                    for (int c = 0; c < cols; c++)
                        scores[c] = (float)(scores[c] * shrink);
                }
                if (prevWeight < 1f || prevWeight > 1f)
                    RescaleRowSimd(acc, prevWeight, valueDim);

                // Step 5: 4-way unrolled normalized V accumulation: acc += sum_c (p_c / newRowSum) * v_c.
                float* vTile = vHead + j0 * vRowStride;
                AccumulateValueTileSimd(acc, scores, vTile, vRowStride, cols, valueDim);
            }
        }

        // Step 6: Copy already-normalized output and emit optional log-sum-exp.
        if (rowSum > 0f)
        {
            for (int d = 0; d < valueDim; d++)
                oRow[d] = acc[d];
            if (lseSlot != null)
                *lseSlot = rowMax + LogScalar(rowSum);
        }
        else
        {
            for (int d = 0; d < valueDim; d++)
                oRow[d] = 0f;
            if (lseSlot != null)
                *lseSlot = float.NegativeInfinity;
        }
    }

    /// <summary>
    /// SIMD float fast path for <see cref="CpuEngine.GroupedQueryAttention{T}"/> when attention weights
    /// must also be materialized. Avoids KV head duplication, per-row score allocations, and generic
    /// numeric virtual dispatch.
    /// </summary>
    [MethodImpl(Hot)]
    internal static unsafe void GroupedQueryAttentionFloat(
        [ReadOnlyOperand] float[] qData, [ReadOnlyOperand] float[] kData, [ReadOnlyOperand] float[] vData,
        float[] outData, float[] weightsData,
        int batch, int numQHeads, int numKVHeads,
        int seqQ, int seqK, int headDim, int valueDim,
        float scale, bool isCausal)
    {
        int totalHeads = batch * numQHeads;
        if (totalHeads <= 0 || seqQ <= 0)
            return;

        int groupSize = numQHeads / numKVHeads;
        long work = (long)totalHeads * seqQ * Math.Max(1, seqK) * (headDim + valueDim);

        fixed (float* pQ = qData, pK = kData, pV = vData, pO = outData, pW = weightsData)
        {
            IntPtr ipQ = (IntPtr)pQ;
            IntPtr ipK = (IntPtr)pK;
            IntPtr ipV = (IntPtr)pV;
            IntPtr ipO = (IntPtr)pO;
            IntPtr ipW = (IntPtr)pW;

            AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, totalHeads, work, bqh =>
            {
                int b = bqh / numQHeads;
                int qh = bqh % numQHeads;
                int kvh = qh / groupSize;

                float* qHead = (float*)ipQ + (b * numQHeads + qh) * seqQ * headDim;
                float* kHead = (float*)ipK + (b * numKVHeads + kvh) * seqK * headDim;
                float* vHead = (float*)ipV + (b * numKVHeads + kvh) * seqK * valueDim;
                float* oHead = (float*)ipO + (b * numQHeads + qh) * seqQ * valueDim;
                float* wHead = (float*)ipW + (b * numQHeads + qh) * seqQ * seqK;

                if (headDim <= DecodeStackLimit)
                {
                    float* qWork = stackalloc float[headDim];
                    GroupedQueryAttentionHeadCore(
                        qHead, kHead, vHead, oHead, wHead, qWork,
                        seqQ, seqK, headDim, valueDim, scale, isCausal);
                }
                else
                {
                    var qHeap = _tlDecodeQScaled;
                    if (qHeap is null || qHeap.Length < headDim)
                        _tlDecodeQScaled = qHeap = new float[headDim];
                    fixed (float* qWork = qHeap)
                    {
                        GroupedQueryAttentionHeadCore(
                            qHead, kHead, vHead, oHead, wHead, qWork,
                            seqQ, seqK, headDim, valueDim, scale, isCausal);
                    }
                }
            }, deterministicSafe: true);
        }
    }

    [MethodImpl(Hot)]
    private static unsafe void GroupedQueryAttentionHeadCore(
        [ReadOnlyOperand] float* qHead, [ReadOnlyOperand] float* kHead, [ReadOnlyOperand] float* vHead, float* oHead, float* wHead, float* qWork,
        int seqQ, int seqK, int headDim, int valueDim, float scale, bool isCausal)
    {
        for (int qi = 0; qi < seqQ; qi++)
        {
            int qPos = qi + (seqK - seqQ);
            int validKeys = isCausal ? Math.Max(0, Math.Min(seqK, qPos + 1)) : seqK;

            float* qRow = qHead + qi * headDim;
            float* wRow = wHead + qi * seqK;
            float* oRow = oHead + qi * valueDim;

            for (int d = 0; d < valueDim; d++)
                oRow[d] = 0f;

            if (validKeys <= 0)
            {
                for (int ki = 0; ki < seqK; ki++)
                    wRow[ki] = 0f;
                continue;
            }

            bool postScale = !TryPrescaleQuery(qRow, qWork, scale, headDim);
            ComputeDecodeScoresSimd(postScale ? qRow : qWork, kHead, headDim, wRow, validKeys, headDim);
            if (postScale)
            {
                for (int ki = 0; ki < validKeys; ki++)
                {
                    float s = wRow[ki];
                    wRow[ki] = (float.IsNaN(s) || s > 0f || s < 0f) ? s * scale : 0f;
                }
            }

            float maxScore = FindMaxSimd(wRow, validKeys);
            float sumExp = ExpShiftedAndSumSimd(wRow, validKeys, maxScore);
            if (sumExp > 0f)
                RescaleRowSimd(wRow, 1f / sumExp, validKeys);

            for (int ki = validKeys; ki < seqK; ki++)
                wRow[ki] = 0f;

            AccumulateValueTileSimd(oRow, wRow, vHead, valueDim, validKeys, valueDim);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void ComputeDecodeScoresSimd(
        [ReadOnlyOperand] float* qScaled, [ReadOnlyOperand] float* kTile, int kRowStride, float* scores, int cols, int headDim)
    {
        int c = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && headDim >= 8)
        {
            int simdHd = headDim & ~7;
            for (; c + 4 <= cols; c += 4)
            {
                float* k0 = kTile + c * kRowStride;
                float* k1 = k0 + kRowStride;
                float* k2 = k1 + kRowStride;
                float* k3 = k2 + kRowStride;

                var acc0 = Vector256<float>.Zero;
                var acc1 = Vector256<float>.Zero;
                var acc2 = Vector256<float>.Zero;
                var acc3 = Vector256<float>.Zero;

                for (int d = 0; d < simdHd; d += 8)
                {
                    var qv = Avx.LoadVector256(qScaled + d);
                    acc0 = Fma.MultiplyAdd(qv, Avx.LoadVector256(k0 + d), acc0);
                    acc1 = Fma.MultiplyAdd(qv, Avx.LoadVector256(k1 + d), acc1);
                    acc2 = Fma.MultiplyAdd(qv, Avx.LoadVector256(k2 + d), acc2);
                    acc3 = Fma.MultiplyAdd(qv, Avx.LoadVector256(k3 + d), acc3);
                }

                float s0 = SimdKernels.HorizontalSum(acc0);
                float s1 = SimdKernels.HorizontalSum(acc1);
                float s2 = SimdKernels.HorizontalSum(acc2);
                float s3 = SimdKernels.HorizontalSum(acc3);

                for (int d = simdHd; d < headDim; d++)
                {
                    float qv = qScaled[d];
                    s0 += qv * k0[d];
                    s1 += qv * k1[d];
                    s2 += qv * k2[d];
                    s3 += qv * k3[d];
                }

                scores[c] = s0;
                scores[c + 1] = s1;
                scores[c + 2] = s2;
                scores[c + 3] = s3;
            }
        }
#endif
        for (; c < cols; c++)
            scores[c] = DotProductSimd(qScaled, kTile + c * kRowStride, headDim);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe float FindMaxSimd([ReadOnlyOperand] float* data, int length)
    {
        float maxVal = float.NegativeInfinity;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && length >= 8)
        {
            var vmax = Vector256.Create(float.NegativeInfinity);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
                vmax = Avx.Max(vmax, Avx.LoadVector256(data + i));
            maxVal = SimdKernels.HorizontalMax(vmax);
        }
#endif
        for (; i < length; i++)
        {
            float v = data[i];
            if (v > maxVal) maxVal = v;
        }
        return maxVal;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe float ExpShiftedAndSumSimd(float* data, int length, float maxVal)
    {
        float sum = 0f;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
        {
            var vMax = Vector256.Create(maxVal);
            var vMinExp = Vector256.Create(-87.0f);
            var vSum = Vector256<float>.Zero;
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var shifted = Avx.Subtract(Avx.LoadVector256(data + i), vMax);
                var ex = SimdKernels.FastExp256(shifted);
                var inRange = Avx.Compare(shifted, vMinExp, FloatComparisonMode.OrderedGreaterThanOrEqualNonSignaling);
                ex = Avx.And(ex, inRange);
                Avx.Store(data + i, ex);
                vSum = Avx.Add(vSum, ex);
            }
            sum = SimdKernels.HorizontalSum(vSum);
        }
#endif
        for (; i < length; i++)
        {
            float ex = ExpScalar(data[i] - maxVal);
            data[i] = ex;
            sum += ex;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void AccumulateValueTileSimd(
        float* acc, [ReadOnlyOperand] float* weights, [ReadOnlyOperand] float* vTile, int vRowStride, int cols, int valueDim)
    {
        int c = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && valueDim >= 8)
        {
            int simdVd = valueDim & ~7;
            for (; c + 4 <= cols; c += 4)
            {
                float w0 = weights[c];
                float w1 = weights[c + 1];
                float w2 = weights[c + 2];
                float w3 = weights[c + 3];

                float* v0 = vTile + c * vRowStride;
                float* v1 = v0 + vRowStride;
                float* v2 = v1 + vRowStride;
                float* v3 = v2 + vRowStride;

                var vw0 = Vector256.Create(w0);
                var vw1 = Vector256.Create(w1);
                var vw2 = Vector256.Create(w2);
                var vw3 = Vector256.Create(w3);

                for (int d = 0; d < simdVd; d += 8)
                {
                    var a = Avx.LoadVector256(acc + d);
                    a = Fma.MultiplyAdd(vw0, Avx.LoadVector256(v0 + d), a);
                    a = Fma.MultiplyAdd(vw1, Avx.LoadVector256(v1 + d), a);
                    a = Fma.MultiplyAdd(vw2, Avx.LoadVector256(v2 + d), a);
                    a = Fma.MultiplyAdd(vw3, Avx.LoadVector256(v3 + d), a);
                    Avx.Store(acc + d, a);
                }

                for (int d = simdVd; d < valueDim; d++)
                    acc[d] += w0 * v0[d] + w1 * v1[d] + w2 * v2[d] + w3 * v3[d];
            }
        }
#endif
        for (; c < cols; c++)
        {
            float w = weights[c];
            if (w != 0f)
                AccumulateRowSimd(acc, vTile + c * vRowStride, w, valueDim);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void ScaleCopySimd([ReadOnlyOperand] float* src, float* dst, float scale, int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && length >= 8)
        {
            var vScale = Vector256.Create(scale);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
                Avx.Store(dst + i, Avx.Multiply(Avx.LoadVector256(src + i), vScale));
        }
#endif
        for (; i < length; i++)
            dst[i] = src[i] * scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ExpScalar(float x)
    {
#if NET5_0_OR_GREATER
        return MathF.Exp(x);
#else
        return (float)Math.Exp(x);
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float LogScalar(float x)
    {
#if NET5_0_OR_GREATER
        return MathF.Log(x);
#else
        return (float)Math.Log(x);
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float TanhScalar(float x)
    {
#if NET5_0_OR_GREATER
        return MathF.Tanh(x);
#else
        return (float)Math.Tanh(x);
#endif
    }
}
