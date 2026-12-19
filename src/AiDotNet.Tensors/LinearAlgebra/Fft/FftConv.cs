// Copyright (c) CrowdTrainer LLC. All rights reserved.
// FFT-based convolution: RFFT → elementwise multiply → IRFFT.
// Wins over direct convolution when kernel is large (K ≳ 31) because direct
// cost is O(H·W·K²) whereas FFT cost is O(H·W·log(H·W)) + per-output-channel
// elementwise mul. Crossover is hardware-dependent; the companion
// FftConvolutionPass has the autotune heuristic.
//
// IMPORTANT: This implementation matches the **cross-correlation** semantics
// that PyTorch's Conv1d / Conv2d use (kernel NOT mathematically flipped) —
// we pre-flip the kernel along its spatial axes so that the FFT-domain
// multiplication corresponds to cross-correlation, not true convolution.
// Result: numerically identical to a direct Conv1d/Conv2d loop.

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra.Fft;

/// <summary>
/// FFT-based convolution helpers. Produces numerically-identical output to
/// direct linear convolution (up to floating-point roundoff).
/// </summary>
public static class FftConv
{
    /// <summary>
    /// 1D FFT-based convolution. Computes <c>y = conv1d(x, kernel, padding=same)</c>
    /// by padding to <c>N + K − 1</c>, RFft-ing both, multiplying spectra, and
    /// IRFft-ing back. Output shape matches <c>x</c>.
    /// </summary>
    /// <param name="input">Real input of shape <c>[..., N]</c>.</param>
    /// <param name="kernel">Real kernel of shape <c>[K]</c> (no batch).</param>
    /// <returns>Convolved output of shape <c>[..., N]</c> (same padding).</returns>
    public static Tensor<T> Conv1DSame<T>(Tensor<T> input, Tensor<T> kernel)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (kernel is null) throw new ArgumentNullException(nameof(kernel));
        if (kernel.Rank != 1) throw new ArgumentException("kernel must be 1D.", nameof(kernel));
        int N = input.Shape[input.Rank - 1];
        int K = kernel.Shape[0];
        int L = N + K - 1;

        // Zero-pad input and kernel to length L.
        var xPadShape = (int[])input._shape.Clone();
        xPadShape[^1] = L;
        var xPad = new Tensor<T>(xPadShape);
        using var xInSrcLease = input.LeaseReadMemory();
        var xInSrc = ReadOnlyKernelArray.Of(xInSrcLease.Memory);
        using var xInDstLease = xPad.LeaseArray();
        var xInDst = xInDstLease.Array;
        int leading = 1;
        for (int i = 0; i < input.Rank - 1; i++) leading *= input._shape[i];
        for (int b = 0; b < leading; b++)
            Array.Copy(xInSrc, b * N, xInDst, b * L, N);

        // Flip kernel along its single axis so that the FFT multiplication
        // corresponds to cross-correlation (ML convention), not pure math
        // convolution.
        var kPad = new Tensor<T>(new[] { L });
        using var kSrcLease = kernel.LeaseReadMemory();
        var kSrc = ReadOnlyKernelArray.Of(kSrcLease.Memory);
        using var kDstLease = kPad.LeaseArray();
        var kDst = kDstLease.Array;
        for (int i = 0; i < K; i++) kDst[i] = kSrc[K - 1 - i];

        var X = Fft.RFft(xPad);
        var KSpec = Fft.RFft(kPad);

        // Broadcast multiply: X has shape [..., 2·(L/2+1)], KSpec has shape [2·(L/2+1)].
        var ops = MathHelper.GetNumericOperations<T>();
        using var XDatLease = X.LeaseReadMemory();
        var XDat = ReadOnlyKernelArray.Of(XDatLease.Memory);
        using var KDatLease = KSpec.LeaseReadMemory();
        var KDat = ReadOnlyKernelArray.Of(KDatLease.Memory);
        int freq = L / 2 + 1;
        var prodT = new Tensor<T>((int[])X._shape.Clone());
        using var prodDLease = prodT.LeaseArray();
        var prodD = prodDLease.Array;
        int rowLen = 2 * freq;
        for (int b = 0; b < leading; b++)
        {
            for (int k = 0; k < freq; k++)
            {
                double xRe = ops.ToDouble(XDat[b * rowLen + 2 * k]);
                double xIm = ops.ToDouble(XDat[b * rowLen + 2 * k + 1]);
                double kRe = ops.ToDouble(KDat[2 * k]);
                double kIm = ops.ToDouble(KDat[2 * k + 1]);
                prodD[b * rowLen + 2 * k] = ops.FromDouble(xRe * kRe - xIm * kIm);
                prodD[b * rowLen + 2 * k + 1] = ops.FromDouble(xRe * kIm + xIm * kRe);
            }
        }

        var full = Fft.IRFft(prodT, L);
        // Crop to "same" padding — center-align K−1 samples onto the border.
        int startOffset = K / 2; // floor division: matches PyTorch conv1d with padding=(K-1)/2 floor
        var outShape = (int[])input._shape.Clone();
        var output = new Tensor<T>(outShape);
        using var fullDLease = full.LeaseReadMemory();
        var fullD = ReadOnlyKernelArray.Of(fullDLease.Memory);
        using var outDLease = output.LeaseArray();
        var outD = outDLease.Array;
        for (int b = 0; b < leading; b++)
            Array.Copy(fullD, b * L + startOffset, outD, b * N, N);
        return output;
    }

    /// <summary>
    /// 2D FFT-based convolution with <c>same</c> padding, <c>stride = 1</c>,
    /// <c>dilation = 1</c>. Output shape matches input spatial dims.
    /// </summary>
    /// <param name="input">Input shape <c>[N, C_in, H, W]</c>.</param>
    /// <param name="weight">Weight shape <c>[C_out, C_in, Kh, Kw]</c>.</param>
    /// <param name="bias">Optional bias shape <c>[C_out]</c>.</param>
    public static Tensor<T> Conv2DSame<T>(Tensor<T> input, Tensor<T> weight, Tensor<T>? bias = null)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (input.Rank != 4) throw new ArgumentException("input must be rank-4 [N, C_in, H, W].", nameof(input));
        if (weight.Rank != 4) throw new ArgumentException("weight must be rank-4 [C_out, C_in, Kh, Kw].", nameof(weight));

        int N = input.Shape[0];
        int Cin = input.Shape[1];
        int H = input.Shape[2];
        int W = input.Shape[3];
        int Cout = weight.Shape[0];
        int CinW = weight.Shape[1];
        int Kh = weight.Shape[2];
        int Kw = weight.Shape[3];
        if (CinW != Cin) throw new ArgumentException($"weight in-channels ({CinW}) must match input channels ({Cin}).");
        if (Kh <= 0 || Kw <= 0)
            throw new ArgumentOutOfRangeException(nameof(weight), $"Kernel spatial dimensions must be positive (got {Kh}x{Kw}).");

        // FFT spatial size: next dimensions that fit the full linear convolution.
        int Lh = H + Kh - 1;
        int Lw = W + Kw - 1;

        var ops = MathHelper.GetNumericOperations<T>();

        // Pre-transform all weight kernels: shape [Cout, Cin, Lh, 2·(Lw/2+1)] complex
        //    (RFft along last spatial dim; FFT along the second spatial dim.)
        int freqW = Lw / 2 + 1;
        int sliceSpecLen = Lh * 2 * freqW;
        int weightSpecLen = Cout * Cin * sliceSpecLen;
        double[] weightSpec = ComputeWeight2DSpectra(weight, Lh, Lw, freqW);
        double[]? biasD = null;
        try
        {
            // For each input [N, Cin] pad to [N, Cin, Lh, Lw], FFT, multiply+sum over Cin
            // per output channel, IFFT, crop to H×W.
            var output = new Tensor<T>(new[] { N, Cout, H, W });
            using var outDLease = output.LeaseArray();
            var outD = outDLease.Array;
            using var inDLease = input.LeaseReadMemory();
            var inD = ReadOnlyKernelArray.Of(inDLease.Memory);

            if (bias is not null)
            {
                if (bias.Rank != 1 || bias.Shape[0] != Cout)
                    throw new ArgumentException($"bias must be 1D with length {Cout}.", nameof(bias));
                biasD = ArrayPool<double>.Shared.Rent(Cout);
                using var bLease = bias.LeaseReadMemory();
                var b = ReadOnlyKernelArray.Of(bLease.Memory);
                for (int i = 0; i < Cout; i++) biasD[i] = ops.ToDouble(b[i]);
            }

            bool isFloat = typeof(T) == typeof(float);
            bool isDouble = typeof(T) == typeof(double);
            int yOff = Kh / 2;
            int xOff = Kw / 2;

            // Batch loop parallelized; each batch rents pooled scratch once and reuses across channels.
            AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, N, (long)N * Cin * sliceSpecLen, n =>
            {
                double[] inputSpec = ArrayPool<double>.Shared.Rent(Cin * sliceSpecLen);
                double[] spatial = Array.Empty<double>();
                double[] accum = Array.Empty<double>();
                double[] rowBuf = Array.Empty<double>();
                double[] colBuf = Array.Empty<double>();
                try
                {
                    spatial = ArrayPool<double>.Shared.Rent(Lh * Lw);
                    accum = ArrayPool<double>.Shared.Rent(sliceSpecLen);
                    rowBuf = ArrayPool<double>.Shared.Rent(2 * Lw);
                    colBuf = ArrayPool<double>.Shared.Rent(2 * Lh);

                    for (int cin = 0; cin < Cin; cin++)
                    {
                        Array.Clear(spatial, 0, Lh * Lw);
                        int inChanBase = (n * Cin + cin) * H * W;
                        if (isFloat)
                        {
                            for (int y = 0; y < H; y++)
                                for (int x = 0; x < W; x++)
                                {
                                    T val = inD[inChanBase + y * W + x];
                                    spatial[y * Lw + x] = Unsafe.As<T, float>(ref val);
                                }
                        }
                        else if (isDouble)
                        {
                            for (int y = 0; y < H; y++)
                                for (int x = 0; x < W; x++)
                                {
                                    T val = inD[inChanBase + y * W + x];
                                    spatial[y * Lw + x] = Unsafe.As<T, double>(ref val);
                                }
                        }
                        else
                        {
                            for (int y = 0; y < H; y++)
                                for (int x = 0; x < W; x++)
                                    spatial[y * Lw + x] = ops.ToDouble(inD[inChanBase + y * W + x]);
                        }
                        Transform2DForwardInto(spatial, inputSpec, cin * sliceSpecLen, Lh, Lw, freqW, rowBuf, colBuf);
                    }

                    // For each output channel: sum over Cin of (inputSpec[cin] .* weightSpec[cout, cin]),
                    // then IFFT2 and crop.
                    for (int cout = 0; cout < Cout; cout++)
                    {
                        Array.Clear(accum, 0, sliceSpecLen);
                        for (int cin = 0; cin < Cin; cin++)
                        {
                            int inBase = cin * sliceSpecLen;
                            int wBase = (cout * Cin + cin) * sliceSpecLen;
                            for (int idx = 0; idx < sliceSpecLen; idx += 2)
                            {
                                double xRe = inputSpec[inBase + idx];
                                double xIm = inputSpec[inBase + idx + 1];
                                double kRe = weightSpec[wBase + idx];
                                double kIm = weightSpec[wBase + idx + 1];
                                accum[idx] += xRe * kRe - xIm * kIm;
                                accum[idx + 1] += xRe * kIm + xIm * kRe;
                            }
                        }
                        // Inverse 2D RFFT: IFFT along rows (complex), then IRFft along cols.
                        Transform2DInverseInto(accum, spatial, Lh, Lw, freqW, rowBuf, colBuf);
                        // Crop to H×W with 'same' offset.
                        double biasVal = biasD is null ? 0.0 : biasD[cout];
                        int outChanBase = (n * Cout + cout) * H * W;
                        if (isFloat)
                        {
                            for (int y = 0; y < H; y++)
                            {
                                int sRow = (y + yOff) * Lw + xOff;
                                int oRow = outChanBase + y * W;
                                for (int x = 0; x < W; x++)
                                {
                                    float fv = (float)(spatial[sRow + x] + biasVal);
                                    outD[oRow + x] = Unsafe.As<float, T>(ref fv);
                                }
                            }
                        }
                        else if (isDouble)
                        {
                            for (int y = 0; y < H; y++)
                            {
                                int sRow = (y + yOff) * Lw + xOff;
                                int oRow = outChanBase + y * W;
                                for (int x = 0; x < W; x++)
                                {
                                    double dv = spatial[sRow + x] + biasVal;
                                    outD[oRow + x] = Unsafe.As<double, T>(ref dv);
                                }
                            }
                        }
                        else
                        {
                            for (int y = 0; y < H; y++)
                            {
                                int sRow = (y + yOff) * Lw + xOff;
                                int oRow = outChanBase + y * W;
                                for (int x = 0; x < W; x++)
                                {
                                    double v = spatial[sRow + x] + biasVal;
                                    outD[oRow + x] = ops.FromDouble(v);
                                }
                            }
                        }
                    }
                }
                finally
                {
                    if (colBuf.Length > 0) ArrayPool<double>.Shared.Return(colBuf);
                    if (rowBuf.Length > 0) ArrayPool<double>.Shared.Return(rowBuf);
                    if (accum.Length > 0) ArrayPool<double>.Shared.Return(accum);
                    if (spatial.Length > 0) ArrayPool<double>.Shared.Return(spatial);
                    ArrayPool<double>.Shared.Return(inputSpec);
                }
            });

            return output;
        }
        finally
        {
            if (biasD is not null) ArrayPool<double>.Shared.Return(biasD);
            if (weightSpecLen > 0) ArrayPool<double>.Shared.Return(weightSpec);
        }
    }

    // ── Internal 2D transform helpers (pooled double[] scratch) ─────────────
    private static double[] ComputeWeight2DSpectra<T>(Tensor<T> weight, int Lh, int Lw, int freqW)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int Cout = weight.Shape[0];
        int Cin = weight.Shape[1];
        int Kh = weight.Shape[2];
        int Kw = weight.Shape[3];
        var ops = MathHelper.GetNumericOperations<T>();
        using var wDLease = weight.LeaseReadMemory();
        var wD = ReadOnlyKernelArray.Of(wDLease.Memory);
        int sliceSpecLen = Lh * 2 * freqW;
        int totalLen = Cout * Cin * sliceSpecLen;
        if (totalLen == 0) return Array.Empty<double>();
        double[] result = ArrayPool<double>.Shared.Rent(totalLen);
        bool isFloat = typeof(T) == typeof(float);
        bool isDouble = typeof(T) == typeof(double);
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, Cout * Cin, totalLen, idx =>
        {
            int cout = idx / Cin;
            int cin = idx % Cin;
            double[] spatial = ArrayPool<double>.Shared.Rent(Lh * Lw);
            double[] rowBuf = Array.Empty<double>();
            double[] colBuf = Array.Empty<double>();
            try
            {
                rowBuf = ArrayPool<double>.Shared.Rent(2 * Lw);
                colBuf = ArrayPool<double>.Shared.Rent(2 * Lh);
                Array.Clear(spatial, 0, Lh * Lw);
                // Flip kernel along both spatial axes so the FFT product
                // realizes cross-correlation (ML conv) rather than pure math
                // convolution.
                int wChanBase = (cout * Cin + cin) * Kh * Kw;
                if (isFloat)
                {
                    for (int y = 0; y < Kh; y++)
                        for (int x = 0; x < Kw; x++)
                        {
                            T val = wD[wChanBase + (Kh - 1 - y) * Kw + (Kw - 1 - x)];
                            spatial[y * Lw + x] = Unsafe.As<T, float>(ref val);
                        }
                }
                else if (isDouble)
                {
                    for (int y = 0; y < Kh; y++)
                        for (int x = 0; x < Kw; x++)
                        {
                            T val = wD[wChanBase + (Kh - 1 - y) * Kw + (Kw - 1 - x)];
                            spatial[y * Lw + x] = Unsafe.As<T, double>(ref val);
                        }
                }
                else
                {
                    for (int y = 0; y < Kh; y++)
                        for (int x = 0; x < Kw; x++)
                            spatial[y * Lw + x] = ops.ToDouble(wD[wChanBase + (Kh - 1 - y) * Kw + (Kw - 1 - x)]);
                }
                Transform2DForwardInto(spatial, result, (cout * Cin + cin) * sliceSpecLen, Lh, Lw, freqW, rowBuf, colBuf);
            }
            finally
            {
                if (colBuf.Length > 0) ArrayPool<double>.Shared.Return(colBuf);
                if (rowBuf.Length > 0) ArrayPool<double>.Shared.Return(rowBuf);
                ArrayPool<double>.Shared.Return(spatial);
            }
        });
        return result;
    }

    // 2D RFFT: real [Lh, Lw] → packed complex [Lh, 2·freqW] written into dst[dstOff..].
    private static void Transform2DForwardInto(
        double[] spatial, double[] dst, int dstOff, int Lh, int Lw, int freqW, double[] rowBuf, double[] colBuf)
    {
        int rowSpecLen = 2 * freqW;
        for (int y = 0; y < Lh; y++)
        {
            Array.Clear(rowBuf, 0, 2 * Lw);
            int sRow = y * Lw;
            for (int x = 0; x < Lw; x++) rowBuf[2 * x] = spatial[sRow + x];
            FftKernels.Transform1D(rowBuf.AsSpan(0, 2 * Lw), Lw, inverse: false, FftNorm.Backward);
            Array.Copy(rowBuf, 0, dst, dstOff + y * rowSpecLen, rowSpecLen);
        }
        // Column-wise complex FFT along the first axis.
        for (int k = 0; k < freqW; k++)
        {
            int colOff = 2 * k;
            for (int y = 0; y < Lh; y++)
            {
                int idx = dstOff + y * rowSpecLen + colOff;
                colBuf[2 * y] = dst[idx];
                colBuf[2 * y + 1] = dst[idx + 1];
            }
            FftKernels.Transform1D(colBuf.AsSpan(0, 2 * Lh), Lh, inverse: false, FftNorm.Backward);
            for (int y = 0; y < Lh; y++)
            {
                int idx = dstOff + y * rowSpecLen + colOff;
                dst[idx] = colBuf[2 * y];
                dst[idx + 1] = colBuf[2 * y + 1];
            }
        }
    }

    // 2D inverse RFFT: packed complex [Lh, 2·freqW] (modified in-place) → real [Lh, Lw] in spatial.
    private static void Transform2DInverseInto(
        double[] rows, double[] spatial, int Lh, int Lw, int freqW, double[] rowBuf, double[] colBuf)
    {
        int rowSpecLen = 2 * freqW;
        // Column-wise inverse complex FFT first.
        for (int k = 0; k < freqW; k++)
        {
            int colOff = 2 * k;
            for (int y = 0; y < Lh; y++)
            {
                int idx = y * rowSpecLen + colOff;
                colBuf[2 * y] = rows[idx];
                colBuf[2 * y + 1] = rows[idx + 1];
            }
            FftKernels.Transform1D(colBuf.AsSpan(0, 2 * Lh), Lh, inverse: true, FftNorm.Backward);
            for (int y = 0; y < Lh; y++)
            {
                int idx = y * rowSpecLen + colOff;
                rows[idx] = colBuf[2 * y];
                rows[idx + 1] = colBuf[2 * y + 1];
            }
        }
        // Row-wise inverse RFft.
        int mirrorEnd = freqW - (Lw % 2 == 0 ? 1 : 0);
        for (int y = 0; y < Lh; y++)
        {
            Array.Copy(rows, y * rowSpecLen, rowBuf, 0, rowSpecLen);
            // Hermitian-mirror for conjugate bins.
            for (int k = 1; k < mirrorEnd; k++)
            {
                rowBuf[2 * (Lw - k)] = rowBuf[2 * k];
                rowBuf[2 * (Lw - k) + 1] = -rowBuf[2 * k + 1];
            }
            FftKernels.Transform1D(rowBuf.AsSpan(0, 2 * Lw), Lw, inverse: true, FftNorm.Backward);
            int sRow = y * Lw;
            for (int x = 0; x < Lw; x++) spatial[sRow + x] = rowBuf[2 * x];
        }
    }
}
