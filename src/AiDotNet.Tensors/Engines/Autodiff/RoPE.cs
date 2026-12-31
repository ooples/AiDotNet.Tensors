using System.Buffers;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Rotary position embeddings — the fused in-place op used by LLaMA,
/// GPT-NeoX, Mistral, and virtually every modern decoder-only LLM.
/// Applies a 2D rotation to every pair of adjacent dims in Q / K
/// where the rotation angle is <c>pos × (base ^ (−2i / headDim))</c>
/// for pair index <c>i</c>.
///
/// <para><b>Why fused:</b> RoPE runs on every token's Q and K vectors
/// per layer. Doing it as (sin, cos, multiply, add) broadcasts materialises
/// three intermediate seq×dim tensors — for long contexts that's
/// O(seqLen × headDim) of wasted memory traffic. The fused kernel
/// rotates in place with two floats of state per (pos, pair).</para>
///
/// <para>Two common variants:</para>
/// <list type="bullet">
/// <item><b>Interleaved</b> — GPT-NeoX / LLaMA default. Dim pair
/// <c>(2i, 2i+1)</c> rotated together.</item>
/// <item><b>Half-rotated</b> — GPT-J / Meta newer. First half and second
/// half of the dim are rotated as two halves (dim i rotates with dim
/// i + headDim/2). Controlled by <see cref="RoPEStyle.HalfRotated"/>.</item>
/// </list>
/// </summary>
public enum RoPEStyle
{
    /// <summary>Rotate adjacent dim pairs — GPT-NeoX / LLaMA.</summary>
    Interleaved,
    /// <summary>Rotate first-half / second-half dim pairs — GPT-J.</summary>
    HalfRotated,
}

/// <summary>
/// Rotary position embeddings helper. Operates on rank-3
/// <c>[batch, seqLen, headDim]</c> or rank-4
/// <c>[batch, heads, seqLen, headDim]</c> tensors in place.
/// </summary>
public static class RoPE
{
    /// <summary>
    /// Apply RoPE to <paramref name="tensor"/> in place.
    /// </summary>
    /// <param name="tensor">Q or K; rank 3 <c>[B, S, D]</c> or rank 4
    /// <c>[B, H, S, D]</c>.</param>
    /// <param name="startPosition">Token-position offset of the first
    /// element on the seq axis. Lets the caller apply RoPE to a single
    /// decode step with the correct absolute position.</param>
    /// <param name="base">Base frequency — <c>10000</c> for LLaMA /
    /// Mistral, <c>500000</c> for LLaMA-3.1.</param>
    /// <param name="style">Pair-rotation layout.</param>
    public static void Apply(
        Tensor<float> tensor,
        int startPosition = 0,
        float @base = 10000f,
        RoPEStyle style = RoPEStyle.Interleaved)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        int rank = tensor.Rank;
        if (rank != 3 && rank != 4)
            throw new ArgumentException(
                $"RoPE expects rank 3 [B, S, D] or rank 4 [B, H, S, D]; got rank {rank}.",
                nameof(tensor));
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();

        int headDim = tensor._shape[rank - 1];
        if ((headDim & 1) != 0)
            throw new ArgumentException(
                $"RoPE requires even headDim (paired rotation); got {headDim}.", nameof(tensor));

        int batch = tensor._shape[0];
        int heads, seqLen;
        if (rank == 3)
        {
            heads = 1;
            seqLen = tensor._shape[1];
        }
        else
        {
            heads = tensor._shape[1];
            seqLen = tensor._shape[2];
        }

        int total = tensor.Length;
        if (total == 0) return;

        int halfDim = headDim / 2;
        int tableLen = seqLen * halfDim;
        float[] invFreq = ArrayPool<float>.Shared.Rent(halfDim);
        float[] cosTable = ArrayPool<float>.Shared.Rent(tableLen);
        float[] sinTable = ArrayPool<float>.Shared.Rent(tableLen);
        try
        {
            double invHeadDim = 2.0 / headDim;
            for (int i = 0; i < halfDim; i++)
                invFreq[i] = (float)(1.0 / Math.Pow(@base, i * invHeadDim));

            for (int s = 0; s < seqLen; s++)
            {
                float pos = s + startPosition;
                int rowOff = s * halfDim;
                for (int i = 0; i < halfDim; i++)
                {
                    float theta = pos * invFreq[i];
#if NET8_0_OR_GREATER
                    (float sinT, float cosT) = MathF.SinCos(theta);
                    cosTable[rowOff + i] = cosT;
                    sinTable[rowOff + i] = sinT;
#else
                    cosTable[rowOff + i] = (float)Math.Cos(theta);
                    sinTable[rowOff + i] = (float)Math.Sin(theta);
#endif
                }
            }

            using var keepData = new KeepAliveScope(tensor);
            using var pinData = tensor.DataUnmarked.Pin();
            unsafe
            {
                fixed (float* pCosFixed = cosTable)
                fixed (float* pSinFixed = sinTable)
                {
                    IntPtr ipData = (IntPtr)pinData.Pointer;
                    IntPtr ipCos = (IntPtr)pCosFixed;
                    IntPtr ipSin = (IntPtr)pSinFixed;
                    int rows = batch * heads * seqLen;
                    int hd = headDim, half = halfDim, sl = seqLen;
                    bool interleaved = style == RoPEStyle.Interleaved;
                    int nChunks = Math.Max(1, Math.Min(rows, CpuParallelSettings.ElementwiseChunkCount(total)));
                    int rowsPerChunk = (rows + nChunks - 1) / nChunks;

                    void ProcessChunk(int startRow, int endRow)
                    {
                        int sIdx = sl == 1 ? 0 : startRow % sl;
                        for (int row = startRow; row < endRow; row++)
                        {
                            float* pRow = (float*)ipData + (long)row * hd;
                            float* pCos = (float*)ipCos + (long)sIdx * half;
                            float* pSin = (float*)ipSin + (long)sIdx * half;
                            if (interleaved)
                            {
                                int i = 0;
#if NET8_0_OR_GREATER
                                if (Avx2.IsSupported && Fma.IsSupported && half >= 4)
                                {
                                    int simd8 = half & ~7;
                                    for (; i < simd8; i += 8)
                                    {
                                        var x0 = Avx.LoadVector256(pRow + (i << 1));
                                        var x1 = Avx.LoadVector256(pRow + (i << 1) + 8);
                                        var xSwap0 = Avx.Permute(x0, 0b10_11_00_01);
                                        var xSwap1 = Avx.Permute(x1, 0b10_11_00_01);
                                        var c0 = Sse.LoadVector128(pCos + i);
                                        var s0 = Sse.LoadVector128(pSin + i);
                                        var c1 = Sse.LoadVector128(pCos + i + 4);
                                        var s1 = Sse.LoadVector128(pSin + i + 4);
                                        var cDup0 = Vector256.Create(Sse.UnpackLow(c0, c0), Sse.UnpackHigh(c0, c0));
                                        var sDup0 = Vector256.Create(Sse.UnpackLow(s0, s0), Sse.UnpackHigh(s0, s0));
                                        var cDup1 = Vector256.Create(Sse.UnpackLow(c1, c1), Sse.UnpackHigh(c1, c1));
                                        var sDup1 = Vector256.Create(Sse.UnpackLow(s1, s1), Sse.UnpackHigh(s1, s1));
                                        Avx.Store(pRow + (i << 1), Fma.MultiplyAddSubtract(x0, cDup0, Avx.Multiply(xSwap0, sDup0)));
                                        Avx.Store(pRow + (i << 1) + 8, Fma.MultiplyAddSubtract(x1, cDup1, Avx.Multiply(xSwap1, sDup1)));
                                    }
                                    int simd4 = half & ~3;
                                    for (; i < simd4; i += 4)
                                    {
                                        var x = Avx.LoadVector256(pRow + (i << 1));
                                        var xSwap = Avx.Permute(x, 0b10_11_00_01);
                                        var c4 = Sse.LoadVector128(pCos + i);
                                        var s4 = Sse.LoadVector128(pSin + i);
                                        var cDup = Vector256.Create(Sse.UnpackLow(c4, c4), Sse.UnpackHigh(c4, c4));
                                        var sDup = Vector256.Create(Sse.UnpackLow(s4, s4), Sse.UnpackHigh(s4, s4));
                                        Avx.Store(pRow + (i << 1), Fma.MultiplyAddSubtract(x, cDup, Avx.Multiply(xSwap, sDup)));
                                    }
                                }
#endif
                                for (; i < half; i++)
                                {
                                    float c = pCos[i];
                                    float sn = pSin[i];
                                    float x = pRow[2 * i];
                                    float y = pRow[2 * i + 1];
                                    pRow[2 * i] = x * c - y * sn;
                                    pRow[2 * i + 1] = x * sn + y * c;
                                }
                            }
                            else
                            {
                                float* pRowHi = pRow + half;
                                int i = 0;
#if NET8_0_OR_GREATER
                                if (Avx2.IsSupported && Fma.IsSupported && half >= 8)
                                {
                                    int simd8 = half & ~7;
                                    for (; i < simd8; i += 8)
                                    {
                                        var x = Avx.LoadVector256(pRow + i);
                                        var y = Avx.LoadVector256(pRowHi + i);
                                        var c = Avx.LoadVector256(pCos + i);
                                        var sn = Avx.LoadVector256(pSin + i);
                                        Avx.Store(pRow + i, Fma.MultiplySubtract(x, c, Avx.Multiply(y, sn)));
                                        Avx.Store(pRowHi + i, Fma.MultiplyAdd(x, sn, Avx.Multiply(y, c)));
                                    }
                                }
#endif
                                for (; i < half; i++)
                                {
                                    float c = pCos[i];
                                    float sn = pSin[i];
                                    float x = pRow[i];
                                    float y = pRowHi[i];
                                    pRow[i] = x * c - y * sn;
                                    pRowHi[i] = x * sn + y * c;
                                }
                            }

                            if (sl != 1)
                            {
                                sIdx++;
                                if (sIdx == sl) sIdx = 0;
                            }
                        }
                    }

                    if (nChunks >= 2)
                    {
                        PersistentParallelExecutor.Instance.Execute(nChunks, chunk =>
                        {
                            int startRow = chunk * rowsPerChunk;
                            int endRow = Math.Min(startRow + rowsPerChunk, rows);
                            if (startRow < endRow) ProcessChunk(startRow, endRow);
                        });
                    }
                    else
                    {
                        ProcessChunk(0, rows);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(invFreq);
            ArrayPool<float>.Shared.Return(cosTable);
            ArrayPool<float>.Shared.Return(sinTable);
        }
    }
}
