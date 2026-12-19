// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CPU reference implementations for the tail of Issue #217:
//   RoI family: RoIAlign, RoIPool, PsRoIAlign, PsRoIPool
//   Audio primitives: Spectrogram, AmplitudeToDB, MuLaw encode/decode,
//                    ComputeDeltas, Resample, PitchShift, TimeStretch
// Matches torchvision 0.15 / torchaudio 2.0 semantics bit-for-bit
// where practical.

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Engines.Compilation;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    // ========================================================================
    // RoI family
    // ========================================================================

    /// <inheritdoc/>
    public virtual Tensor<T> RoIAlign<T>(Tensor<T> input, Tensor<T> boxes,
        int outputHeight, int outputWidth,
        float spatialScale, int samplingRatio, bool aligned)
    {
        if (TryRecordCompiledOp("RoIAlign", new Tensor<T>?[] { input, boxes }, e => e.RoIAlign(input, boxes, outputHeight, outputWidth, spatialScale, samplingRatio, aligned), out var compiledNode))
            return compiledNode;
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (boxes == null) throw new ArgumentNullException(nameof(boxes));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { input, boxes },
                engine => engine.RoIAlign(
                    input, boxes, outputHeight, outputWidth, spatialScale, samplingRatio, aligned));
        var result = RoIAlignImpl(input, boxes, outputHeight, outputWidth, spatialScale, samplingRatio, aligned);
        DifferentiableOps.RecordBinary("RoIAlign", result, input, boxes,
            BackwardFunctions<T>.RoIAlignBackward,
            new object[] { outputHeight, outputWidth, spatialScale, samplingRatio, aligned });
        return result;
    }

    private Tensor<T> RoIAlignImpl<T>(Tensor<T> input, Tensor<T> boxes,
        int outputHeight, int outputWidth,
        float spatialScale, int samplingRatio, bool aligned)
    {
        if (input.Rank != 4) throw new ArgumentException("RoIAlign input must be [N, C, H, W].");
        if (boxes.Rank != 2 || boxes._shape[1] != 5)
            throw new ArgumentException("RoIAlign boxes must be [K, 5] = (batch_idx, x1, y1, x2, y2).");
        int K = boxes._shape[0];
        if (K == 0) return new Tensor<T>(new[] { K, input._shape[1], outputHeight, outputWidth });

        // Taps once per (RoI, bin), then a parallel gather over (RoI, channel); see RoIAlignPlan.
        return RoIAlignPlan.Forward(input, boxes, outputHeight, outputWidth, spatialScale, samplingRatio, aligned);
    }

    /// <summary>Bilinear sample with zero-padding (RoIAlign convention).</summary>
    private static double BilinearSample<T>(ReadOnlySpan<T> src, int planeBase,
        double y, double x, int H, int W, Interfaces.INumericOperations<T> ops)
    {
        if (y < -1.0 || y > H || x < -1.0 || x > W) return 0.0;
        if (y <= 0) y = 0;
        if (x <= 0) x = 0;
        int y0 = (int)y;
        int x0 = (int)x;
        int y1 = y0 + 1 >= H ? H - 1 : y0 + 1;
        int x1 = x0 + 1 >= W ? W - 1 : x0 + 1;
        if (y0 >= H - 1) { y0 = y1 = H - 1; y = y0; }
        if (x0 >= W - 1) { x0 = x1 = W - 1; x = x0; }
        double ly = y - y0, lx = x - x0;
        double hy = 1.0 - ly, hx = 1.0 - lx;
        double v00 = ops.ToDouble(src[planeBase + y0 * W + x0]);
        double v01 = ops.ToDouble(src[planeBase + y0 * W + x1]);
        double v10 = ops.ToDouble(src[planeBase + y1 * W + x0]);
        double v11 = ops.ToDouble(src[planeBase + y1 * W + x1]);
        return hy * hx * v00 + hy * lx * v01 + ly * hx * v10 + ly * lx * v11;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> RoIPool<T>(Tensor<T> input, Tensor<T> boxes,
        int outputHeight, int outputWidth, float spatialScale)
    {
        if (TryRecordCompiledOp("RoIPool", new Tensor<T>?[] { input, boxes }, e => e.RoIPool(input, boxes, outputHeight, outputWidth, spatialScale), out var compiledNode))
            return compiledNode;
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (boxes == null) throw new ArgumentNullException(nameof(boxes));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { input, boxes },
                engine => engine.RoIPool(input, boxes, outputHeight, outputWidth, spatialScale));
        var result = RoIPoolImpl(input, boxes, outputHeight, outputWidth, spatialScale);
        DifferentiableOps.RecordBinary("RoIPool", result, input, boxes,
            BackwardFunctions<T>.RoIPoolBackward,
            new object[] { outputHeight, outputWidth, spatialScale });
        return result;
    }

    /// <summary>
    /// The input window [hs, he) x [ws, we) that RoIPool reduces for output cell (ph, pw) of box k, shared by the
    /// forward and its backward so the gradient reaches the pixel the forward picked.
    /// </summary>
    /// <remarks>
    /// For float tensors every step is float arithmetic, as in the GPU kernels and torchvision (which compute in the
    /// tensor's type): the scaled box coordinate, its rounding (half away from zero, C's round) and the bin edges. In
    /// double a float box such as 0.7f at scale 5 scales to 3.4999999 and rounds to 3, where the float product rounds
    /// to 3.5 and then to 4; the forward and backward then chose different windows.
    /// </remarks>
    internal static (int Hs, int He, int Ws, int We) RoIPoolWindow<T>(ReadOnlySpan<T> boxes, int k, float spatialScale,
        int outH, int outW, int ph, int pw, int H, int W)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int hs, he, ws, we;
        if (typeof(T) == typeof(float))
        {
            int x1 = RoundAway(FloatMultiply((float)ops.ToDouble(boxes[k * 5 + 1]), spatialScale));
            int y1 = RoundAway(FloatMultiply((float)ops.ToDouble(boxes[k * 5 + 2]), spatialScale));
            int x2 = RoundAway(FloatMultiply((float)ops.ToDouble(boxes[k * 5 + 3]), spatialScale));
            int y2 = RoundAway(FloatMultiply((float)ops.ToDouble(boxes[k * 5 + 4]), spatialScale));
            float binH = FloatDivide(Math.Max(y2 - y1 + 1, 1), outH);
            float binW = FloatDivide(Math.Max(x2 - x1 + 1, 1), outW);
            hs = (int)Math.Floor(FloatMultiply(ph, binH)) + y1;
            he = (int)Math.Ceiling(FloatMultiply(ph + 1, binH)) + y1;
            ws = (int)Math.Floor(FloatMultiply(pw, binW)) + x1;
            we = (int)Math.Ceiling(FloatMultiply(pw + 1, binW)) + x1;
        }
        else
        {
            int x1 = RoundAway(ops.ToDouble(boxes[k * 5 + 1]) * spatialScale);
            int y1 = RoundAway(ops.ToDouble(boxes[k * 5 + 2]) * spatialScale);
            int x2 = RoundAway(ops.ToDouble(boxes[k * 5 + 3]) * spatialScale);
            int y2 = RoundAway(ops.ToDouble(boxes[k * 5 + 4]) * spatialScale);
            double binH = (double)Math.Max(y2 - y1 + 1, 1) / outH;
            double binW = (double)Math.Max(x2 - x1 + 1, 1) / outW;
            hs = (int)Math.Floor(ph * binH) + y1;
            he = (int)Math.Ceiling((ph + 1) * binH) + y1;
            ws = (int)Math.Floor(pw * binW) + x1;
            we = (int)Math.Ceiling((pw + 1) * binW) + x1;
        }

        return (Math.Min(Math.Max(hs, 0), H), Math.Min(Math.Max(he, 0), H),
            Math.Min(Math.Max(ws, 0), W), Math.Min(Math.Max(we, 0), W));
    }

    // torchvision and the GPU kernels use C round/roundf: midpoint values round away from zero. Math.Round's default
    // ties-to-even selected a different pooling cell for coordinates such as 0.5.
    private static int RoundAway(double v) => (int)Math.Round(v, MidpointRounding.AwayFromZero);

    // One correctly rounded IEEE float multiply or divide, on every JIT. C# lets float arithmetic run at higher
    // precision (the .NET Framework x86 JIT keeps it on the x87 stack), and passing a float product to a double
    // parameter need not round it to float first, so a float * float written inline is not guaranteed to be the float
    // product. In double the product of two floats is exact, and their quotient rounds innocuously (53 >= 2 * 24 + 2
    // bits), so the single rounding to float below gives exactly the float result the GPU kernels and torchvision use.
    private static float FloatMultiply(float a, float b) => (float)((double)a * b);
    private static float FloatDivide(float a, float b) => (float)((double)a / b);

    private Tensor<T> RoIPoolImpl<T>(Tensor<T> input, Tensor<T> boxes,
        int outputHeight, int outputWidth, float spatialScale)
    {
        if (input.Rank != 4) throw new ArgumentException("RoIPool input must be [N, C, H, W].");
        if (boxes.Rank != 2 || boxes._shape[1] != 5) throw new ArgumentException("RoIPool boxes must be [K, 5].");
        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        int K = boxes._shape[0];
        var output = new Tensor<T>(new[] { K, C, outputHeight, outputWidth });
        if (K == 0) return output;

        var ops = MathHelper.GetNumericOperations<T>();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var bLease = boxes.Lease();
        var b = bLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        T negInf = ops.FromDouble(double.NegativeInfinity);

        for (int k = 0; k < K; k++)
        {
            int n = (int)ops.ToDouble(b[k * 5]);
            if (n < 0 || n >= N) throw new ArgumentException("RoIPool batch idx out of range.");
            for (int c = 0; c < C; c++)
            {
                int planeBase = (n * C + c) * H * W;
                for (int ph = 0; ph < outputHeight; ph++)
                for (int pw = 0; pw < outputWidth; pw++)
                {
                    var (hstart, hend, wstart, wend) = RoIPoolWindow(b, k, spatialScale, outputHeight, outputWidth, ph, pw, H, W);
                    bool empty = hend <= hstart || wend <= wstart;
                    double best = empty ? 0.0 : double.NegativeInfinity;
                    for (int yy = hstart; yy < hend; yy++)
                    for (int xx = wstart; xx < wend; xx++)
                    {
                        double v = ops.ToDouble(src[planeBase + yy * W + xx]);
                        if (v > best) best = v;
                    }
                    dst[((k * C + c) * outputHeight + ph) * outputWidth + pw] =
                        empty ? ops.Zero : ops.FromDouble(best);
                }
            }
        }
        return output;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> PsRoIAlign<T>(Tensor<T> input, Tensor<T> boxes,
        int outputHeight, int outputWidth, int outputChannels,
        float spatialScale, int samplingRatio)
    {
        if (TryRecordCompiledOp("PsRoIAlign", new Tensor<T>?[] { input, boxes }, e => e.PsRoIAlign(input, boxes, outputHeight, outputWidth, outputChannels, spatialScale, samplingRatio), out var compiledNode))
            return compiledNode;
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (boxes == null) throw new ArgumentNullException(nameof(boxes));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { input, boxes },
                engine => engine.PsRoIAlign(
                    input, boxes, outputHeight, outputWidth, outputChannels, spatialScale,
                    samplingRatio));
        var result = PsRoIAlignImpl(input, boxes, outputHeight, outputWidth, outputChannels, spatialScale, samplingRatio);
        DifferentiableOps.RecordBinary("PsRoIAlign", result, input, boxes,
            BackwardFunctions<T>.PsRoIAlignBackward,
            new object[] { outputHeight, outputWidth, outputChannels, spatialScale, samplingRatio });
        return result;
    }

    private Tensor<T> PsRoIAlignImpl<T>(Tensor<T> input, Tensor<T> boxes,
        int outputHeight, int outputWidth, int outputChannels,
        float spatialScale, int samplingRatio)
    {
        if (input.Rank != 4) throw new ArgumentException("PsRoIAlign input must be [N, C, H, W].");
        if (boxes.Rank != 2 || boxes._shape[1] != 5)
            throw new ArgumentException("PsRoIAlign boxes must be [K, 5] = (batch_idx, x1, y1, x2, y2).");
        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        if (C != outputChannels * outputHeight * outputWidth)
            throw new ArgumentException($"PsRoIAlign requires C == outputChannels * outH * outW ({outputChannels * outputHeight * outputWidth}); got {C}.");
        int K = boxes._shape[0];
        var output = new Tensor<T>(new[] { K, outputChannels, outputHeight, outputWidth });
        if (K == 0) return output;

        var ops = MathHelper.GetNumericOperations<T>();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var bLease = boxes.Lease();
        var b = bLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;

        for (int k = 0; k < K; k++)
        {
            int n = (int)ops.ToDouble(b[k * 5]);
            if (n < 0 || n >= N)
                throw new ArgumentException($"PsRoIAlign batch idx {n} out of range [0, {N}).");
            double x1 = ops.ToDouble(b[k * 5 + 1]) * spatialScale;
            double y1 = ops.ToDouble(b[k * 5 + 2]) * spatialScale;
            double x2 = ops.ToDouble(b[k * 5 + 3]) * spatialScale;
            double y2 = ops.ToDouble(b[k * 5 + 4]) * spatialScale;
            double roiW = Math.Max(x2 - x1, 0.1);
            double roiH = Math.Max(y2 - y1, 0.1);
            double binH = roiH / outputHeight;
            double binW = roiW / outputWidth;

            int ry = samplingRatio > 0 ? samplingRatio : (int)Math.Ceiling(roiH / outputHeight);
            int rx = samplingRatio > 0 ? samplingRatio : (int)Math.Ceiling(roiW / outputWidth);
            if (ry < 1) ry = 1;
            if (rx < 1) rx = 1;

            for (int co = 0; co < outputChannels; co++)
            for (int ph = 0; ph < outputHeight; ph++)
            for (int pw = 0; pw < outputWidth; pw++)
            {
                int c = (co * outputHeight + ph) * outputWidth + pw;
                int planeBase = (n * C + c) * H * W;
                double acc = 0;
                for (int iy = 0; iy < ry; iy++)
                {
                    double sy = y1 + ph * binH + (iy + 0.5) * binH / ry;
                    for (int ix = 0; ix < rx; ix++)
                    {
                        double sx = x1 + pw * binW + (ix + 0.5) * binW / rx;
                        acc += BilinearSample(src, planeBase, sy, sx, H, W, ops);
                    }
                }
                dst[((k * outputChannels + co) * outputHeight + ph) * outputWidth + pw] =
                    ops.FromDouble(acc / (ry * rx));
            }
        }
        return output;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> PsRoIPool<T>(Tensor<T> input, Tensor<T> boxes,
        int outputHeight, int outputWidth, int outputChannels, float spatialScale)
    {
        if (TryRecordCompiledOp("PsRoIPool", new Tensor<T>?[] { input, boxes }, e => e.PsRoIPool(input, boxes, outputHeight, outputWidth, outputChannels, spatialScale), out var compiledNode))
            return compiledNode;
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (boxes == null) throw new ArgumentNullException(nameof(boxes));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { input, boxes },
                engine => engine.PsRoIPool(
                    input, boxes, outputHeight, outputWidth, outputChannels, spatialScale));
        var result = PsRoIPoolImpl(input, boxes, outputHeight, outputWidth, outputChannels, spatialScale);
        DifferentiableOps.RecordBinary("PsRoIPool", result, input, boxes,
            BackwardFunctions<T>.PsRoIPoolBackward,
            new object[] { outputHeight, outputWidth, outputChannels, spatialScale });
        return result;
    }

    private Tensor<T> PsRoIPoolImpl<T>(Tensor<T> input, Tensor<T> boxes,
        int outputHeight, int outputWidth, int outputChannels, float spatialScale)
    {
        if (input.Rank != 4) throw new ArgumentException("PsRoIPool input must be [N, C, H, W].");
        if (boxes.Rank != 2 || boxes._shape[1] != 5)
            throw new ArgumentException("PsRoIPool boxes must be [K, 5].");
        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        if (C != outputChannels * outputHeight * outputWidth)
            throw new ArgumentException("PsRoIPool requires C == outputChannels * outH * outW.");
        int K = boxes._shape[0];
        var output = new Tensor<T>(new[] { K, outputChannels, outputHeight, outputWidth });
        if (K == 0) return output;

        var ops = MathHelper.GetNumericOperations<T>();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var bLease = boxes.Lease();
        var b = bLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;

        for (int k = 0; k < K; k++)
        {
            int n = (int)ops.ToDouble(b[k * 5]);
            if (n < 0 || n >= N)
                throw new ArgumentException($"PsRoIPool batch idx {n} out of range [0, {N}).");
            double x1 = ops.ToDouble(b[k * 5 + 1]) * spatialScale;
            double y1 = ops.ToDouble(b[k * 5 + 2]) * spatialScale;
            double x2 = ops.ToDouble(b[k * 5 + 3]) * spatialScale;
            double y2 = ops.ToDouble(b[k * 5 + 4]) * spatialScale;
            double binH = Math.Max(y2 - y1, 0.1) / outputHeight;
            double binW = Math.Max(x2 - x1, 0.1) / outputWidth;

            for (int co = 0; co < outputChannels; co++)
            for (int ph = 0; ph < outputHeight; ph++)
            for (int pw = 0; pw < outputWidth; pw++)
            {
                int c = (co * outputHeight + ph) * outputWidth + pw;
                int planeBase = (n * C + c) * H * W;
                int hs = Math.Max(0, (int)Math.Floor(y1 + ph * binH));
                int he = Math.Min(H, (int)Math.Ceiling(y1 + (ph + 1) * binH));
                int ws = Math.Max(0, (int)Math.Floor(x1 + pw * binW));
                int we = Math.Min(W, (int)Math.Ceiling(x1 + (pw + 1) * binW));
                double acc = 0; int count = 0;
                for (int yy = hs; yy < he; yy++)
                for (int xx = ws; xx < we; xx++)
                {
                    acc += ops.ToDouble(src[planeBase + yy * W + xx]);
                    count++;
                }
                dst[((k * outputChannels + co) * outputHeight + ph) * outputWidth + pw] =
                    count > 0 ? ops.FromDouble(acc / count) : ops.Zero;
            }
        }
        return output;
    }

    // ========================================================================
    // Audio primitives
    // ========================================================================

    /// <inheritdoc/>
    public virtual Tensor<T> Spectrogram<T>(Tensor<T> waveform, int nFft, int hopLength, int winLength, Tensor<T>? window = null)
    {
        if (TryRecordCompiledOp("Spectrogram", new Tensor<T>?[] { waveform, window }, e => e.Spectrogram(waveform, nFft, hopLength, winLength, window), out var compiledNode))
            return compiledNode;
        if (waveform == null) throw new ArgumentNullException(nameof(waveform));
        if (GraphMode.IsInferenceTrace)
        {
            Tensor<T>[] inputs = window is null ? new[] { waveform } : new[] { waveform, window };
            return CaptureInferenceKernel(
                inputs,
                engine => engine.Spectrogram(waveform, nFft, hopLength, winLength, window));
        }
        // Run STFT and return only magnitude. Backward uses the saved
        // phase to pipe the magnitude gradient through ISTFT — see
        // BackwardFunctions<T>.SpectrogramBackward.
        var win = window ?? HannWindow<T>(winLength);
        // Without a tape here: this op records its own edge below, and STFT's own edges would count the gradient twice.
        Tensor<T> mag, phase;
        using (new NoGradScope<T>())
            STFT(waveform, nFft, hopLength, win, center: true, out mag, out phase);
        int origLength = waveform._shape[waveform.Rank - 1];
        DifferentiableOps.RecordUnary(
            "Spectrogram", mag, waveform,
            BackwardFunctions<T>.SpectrogramBackward,
            new object[] { nFft, hopLength, win, phase, origLength });
        return mag;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> StftPhase<T>(Tensor<T> waveform, int nFft, int hopLength, int winLength, Tensor<T>? window = null)
    {
        if (TryRecordCompiledOp("StftPhase", new Tensor<T>?[] { waveform, window }, e => e.StftPhase(waveform, nFft, hopLength, winLength, window), out var compiledNode))
            return compiledNode;
        if (waveform == null) throw new ArgumentNullException(nameof(waveform));
        if (GraphMode.IsInferenceTrace)
        {
            Tensor<T>[] inputs = window is null ? new[] { waveform } : new[] { waveform, window };
            return CaptureInferenceKernel(
                inputs,
                engine => engine.StftPhase(waveform, nFft, hopLength, winLength, window));
        }

        // The mirror of Spectrogram: same STFT, the other output kept, and the discarded half
        // saved for the backward, which needs the magnitudes to scale each bin by 1/|C|.
        var win = window ?? HannWindow<T>(winLength);
        // Without a tape here: this op records its own edge below, and STFT's own edges would count the gradient twice.
        Tensor<T> mag, phase;
        using (new NoGradScope<T>())
            STFT(waveform, nFft, hopLength, win, center: true, out mag, out phase);
        int origLength = waveform._shape[waveform.Rank - 1];
        DifferentiableOps.RecordUnary(
            "StftPhase", phase, waveform,
            BackwardFunctions<T>.StftPhaseBackward,
            new object[] { nFft, hopLength, win, mag, origLength });
        return phase;
    }

    private static Tensor<T> HannWindow<T>(int n)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var w = new Tensor<T>(new[] { n });
        using var sLease = w.LeaseWritable();
        var s = sLease.Span;
        for (int i = 0; i < n; i++)
            s[i] = ops.FromDouble(0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / Math.Max(1, n - 1)));
        return w;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> AmplitudeToDB<T>(Tensor<T> input, float minAmplitude = 1e-10f, float? topDb = null)
    {
        if (TryRecordCompiledOp("AmplitudeToDB", new Tensor<T>?[] { input }, e => e.AmplitudeToDB(input, minAmplitude, topDb), out var compiledNode))
            return compiledNode;
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { input }, engine => engine.AmplitudeToDB(input, minAmplitude, topDb));
        var result = AmplitudeToDBImpl(input, minAmplitude, topDb);
        // A topDb-clipped output is peak - topDb, so its gradient belongs to the peak; the backward recomputes the
        // clip from the input and topDb.
        DifferentiableOps.RecordUnary("AmplitudeToDB", result, input,
            BackwardFunctions<T>.AmplitudeToDBBackward,
            topDb.HasValue ? new object[] { minAmplitude, topDb.Value } : new object[] { minAmplitude });
        return result;
    }

    /// <summary>
    /// The smallest amplitude AmplitudeToDB takes the log of, whatever minAmplitude asks for: the forward clamps to
    /// max(x, max(this, minAmplitude)) and its backward routes gradient by the same threshold.
    /// </summary>
    internal const double AmplitudeToDBFloor = 1e-20;

    private Tensor<T> AmplitudeToDBImpl<T>(Tensor<T> input, float minAmplitude, float? topDb)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        var result = new Tensor<T>(input._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        double minAmp = Math.Max(AmplitudeToDBFloor, minAmplitude);
        double peak = double.NegativeInfinity;
        for (int i = 0; i < src.Length; i++)
        {
            double v = Math.Max(ops.ToDouble(src[i]), minAmp);
            double db = 20.0 * Math.Log10(v);
            if (db > peak) peak = db;
            dst[i] = ops.FromDouble(db);
        }
        if (topDb.HasValue)
        {
            double floor = peak - topDb.Value;
            for (int i = 0; i < dst.Length; i++)
            {
                double v = ops.ToDouble(dst[i]);
                if (v < floor) dst[i] = ops.FromDouble(floor);
            }
        }
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<int> MuLawEncoding<T>(Tensor<T> input, int quantizationChannels = 256)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        if (quantizationChannels < 2)
            throw new ArgumentException("quantizationChannels must be >= 2 (μ = qc − 1 must be positive).",
                nameof(quantizationChannels));
        var ops = MathHelper.GetNumericOperations<T>();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        var result = new Tensor<int>(input._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        double mu = quantizationChannels - 1;
        double invLogMu = 1.0 / Log1pFallback(mu);
        if (typeof(T) == typeof(float))
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src));
            for (int i = 0; i < src.Length; i++)
            {
                double x = Unsafe.Add(ref sRef, i);
                if (x > 1.0) x = 1.0; else if (x < -1.0) x = -1.0;
                double y = Math.Sign(x) * Log1pFallback(mu * Math.Abs(x)) * invLogMu;
                int q = (int)Math.Floor((y + 1.0) * 0.5 * mu + 0.5);
                if (q < 0) q = 0; else if (q > mu) q = (int)mu;
                dst[i] = q;
            }
            return result;
        }
        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src));
            for (int i = 0; i < src.Length; i++)
            {
                double x = Unsafe.Add(ref sRef, i);
                if (x > 1.0) x = 1.0; else if (x < -1.0) x = -1.0;
                double y = Math.Sign(x) * Log1pFallback(mu * Math.Abs(x)) * invLogMu;
                int q = (int)Math.Floor((y + 1.0) * 0.5 * mu + 0.5);
                if (q < 0) q = 0; else if (q > mu) q = (int)mu;
                dst[i] = q;
            }
            return result;
        }
        double logMu = Log1pFallback(mu);
        for (int i = 0; i < src.Length; i++)
        {
            double x = ops.ToDouble(src[i]);
            if (x > 1) x = 1; else if (x < -1) x = -1;
            double y = Math.Sign(x) * Log1pFallback(mu * Math.Abs(x)) / logMu;
            int q = (int)Math.Floor((y + 1) * 0.5 * mu + 0.5);
            if (q < 0) q = 0; else if (q > mu) q = (int)mu;
            dst[i] = q;
        }
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> MuLawDecoding<T>(Tensor<int> input, int quantizationChannels = 256)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (quantizationChannels < 2)
            throw new ArgumentException("quantizationChannels must be >= 2.", nameof(quantizationChannels));
        var ops = MathHelper.GetNumericOperations<T>();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        var result = new Tensor<T>(input._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        double mu = quantizationChannels - 1;
        double invMu = 1.0 / mu;
        double onePlusMu = 1.0 + mu;
        if (typeof(T) == typeof(float))
        {
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst));
            for (int i = 0; i < src.Length; i++)
            {
                double y = (src[i] * invMu) * 2.0 - 1.0;
                Unsafe.Add(ref dRef, i) = (float)(Math.Sign(y) * (Math.Pow(onePlusMu, Math.Abs(y)) - 1.0) * invMu);
            }
            return result;
        }
        if (typeof(T) == typeof(double))
        {
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst));
            for (int i = 0; i < src.Length; i++)
            {
                double y = (src[i] * invMu) * 2.0 - 1.0;
                Unsafe.Add(ref dRef, i) = Math.Sign(y) * (Math.Pow(onePlusMu, Math.Abs(y)) - 1.0) * invMu;
            }
            return result;
        }
        for (int i = 0; i < src.Length; i++)
        {
            double q = src[i];
            double y = (q / mu) * 2 - 1;
            double x = Math.Sign(y) * (Math.Pow(1 + mu, Math.Abs(y)) - 1) / mu;
            dst[i] = ops.FromDouble(x);
        }
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> ComputeDeltas<T>(Tensor<T> input, int winLength = 5)
    {
        if (TryRecordCompiledOp("ComputeDeltas", new Tensor<T>?[] { input }, e => e.ComputeDeltas(input, winLength), out var compiledNode))
            return compiledNode;
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { input }, engine => engine.ComputeDeltas(input, winLength));
        var result = ComputeDeltasImpl(input, winLength);
        DifferentiableOps.RecordUnary("ComputeDeltas", result, input,
            BackwardFunctions<T>.ComputeDeltasBackward,
            new object[] { winLength });
        return result;
    }

    private Tensor<T> ComputeDeltasImpl<T>(Tensor<T> input, int winLength)
    {
        if (winLength < 3 || (winLength & 1) == 0)
            throw new ArgumentException("winLength must be an odd integer >= 3.");
        int n = winLength / 2;
        // torchaudio convention: denom = 2 * Σ k² for k=1..n.
        double denom = 0.0;
        for (int i = 1; i <= n; i++) denom += 2.0 * i * i;
        int rank = input.Rank;
        if (rank < 1) throw new ArgumentException("input must have at least 1 axis.");
        int tLen = input._shape[rank - 1];
        if (tLen <= 0)
            return new Tensor<T>((int[])input._shape.Clone());
        int leading = input.Length / tLen;

        var result = new Tensor<T>(input._shape);
        var ops = MathHelper.GetNumericOperations<T>();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        double invDenom = 1.0 / denom;

        if (typeof(T) == typeof(float))
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst));
            for (int row = 0; row < leading; row++)
            {
                int base_ = row * tLen;
                for (int t = 0; t < tLen; t++)
                {
                    double acc = 0.0;
                    for (int k = 1; k <= n; k++)
                    {
                        int left = t - k < 0 ? 0 : t - k;
                        int right = t + k >= tLen ? tLen - 1 : t + k;
                        acc += k * ((double)Unsafe.Add(ref sRef, base_ + right) - Unsafe.Add(ref sRef, base_ + left));
                    }
                    Unsafe.Add(ref dRef, base_ + t) = (float)(acc * invDenom);
                }
            }
            return result;
        }

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst));
            for (int row = 0; row < leading; row++)
            {
                int base_ = row * tLen;
                for (int t = 0; t < tLen; t++)
                {
                    double acc = 0.0;
                    for (int k = 1; k <= n; k++)
                    {
                        int left = t - k < 0 ? 0 : t - k;
                        int right = t + k >= tLen ? tLen - 1 : t + k;
                        acc += k * (Unsafe.Add(ref sRef, base_ + right) - Unsafe.Add(ref sRef, base_ + left));
                    }
                    Unsafe.Add(ref dRef, base_ + t) = acc * invDenom;
                }
            }
            return result;
        }

        for (int row = 0; row < leading; row++)
        {
            int base_ = row * tLen;
            for (int t = 0; t < tLen; t++)
            {
                double acc = 0;
                for (int k = 1; k <= n; k++)
                {
                    int left = t - k < 0 ? 0 : t - k;
                    int right = t + k >= tLen ? tLen - 1 : t + k;
                    acc += k * (ops.ToDouble(src[base_ + right]) - ops.ToDouble(src[base_ + left]));
                }
                dst[base_ + t] = ops.FromDouble(acc / denom);
            }
        }
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> Resample<T>(Tensor<T> waveform, int origRate, int newRate)
    {
        if (TryRecordCompiledOp("Resample", new Tensor<T>?[] { waveform }, e => e.Resample(waveform, origRate, newRate), out var compiledNode))
            return compiledNode;
        if (waveform == null) throw new ArgumentNullException(nameof(waveform));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { waveform }, engine => engine.Resample(waveform, origRate, newRate));
        var result = ResampleImpl(waveform, origRate, newRate);
        DifferentiableOps.RecordUnary("Resample", result, waveform,
            BackwardFunctions<T>.ResampleBackward,
            new object[] { origRate, newRate });
        return result;
    }

    private Tensor<T> ResampleImpl<T>(Tensor<T> waveform, int origRate, int newRate)
    {
        if (origRate <= 0 || newRate <= 0) throw new ArgumentException("rates must be positive.");
        if (waveform.Rank < 1) throw new ArgumentException("waveform must have at least 1 axis.");
        if (waveform._shape[waveform.Rank - 1] == 0)
        {
            var empty = (int[])waveform._shape.Clone();
            empty[waveform.Rank - 1] = 0;
            return new Tensor<T>(empty);
        }
        if (origRate == newRate) return waveform.Clone();
        int gcd = Gcd(origRate, newRate);
        int up = newRate / gcd;
        int down = origRate / gcd;
        // Simplified low-pass sinc kernel. Use a short filter (half-width =
        // maxRate / gcd * 16) to keep CPU cost bounded.
        int halfWidth = Math.Max(8, Math.Min(256, up * 8));
        int tapCount = 2 * halfWidth + 1;
        double cutoff = 1.0 / Math.Max(up, down);

        // Output length for 1D or multi-axis: resample along last axis.
        int tIn = waveform._shape[waveform.Rank - 1];
        int tOut = (int)((long)tIn * up / down);
        var outShape = (int[])waveform._shape.Clone();
        outShape[waveform.Rank - 1] = tOut;
        var result = new Tensor<T>(outShape);
        var ops = MathHelper.GetNumericOperations<T>();
        using var srcLease = waveform.Lease();
        var src = srcLease.Span;
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        int leading = waveform.Length / tIn;
        double[] hannTable = ArrayPool<double>.Shared.Rent(tapCount);
        try
        {
            for (int k = -halfWidth; k <= halfWidth; k++)
                hannTable[k + halfWidth] = Hann(k, halfWidth);

            if (typeof(T) == typeof(float))
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst));
                for (int row = 0; row < leading; row++)
                {
                    int sBase = row * tIn, dBase = row * tOut;
                    for (int ot = 0; ot < tOut; ot++)
                    {
                        long num = (long)ot * down;
                        int centre = (int)(num / up);
                        double frac = (double)(num % up) / up;
                        int kMin = Math.Max(-halfWidth, -centre);
                        int kMax = Math.Min(halfWidth, tIn - 1 - centre);
                        double acc = 0.0;
                        double weightSum = 0.0;
                        for (int k = kMin; k <= kMax; k++)
                        {
                            double w = Sinc((k - frac) * cutoff) * hannTable[k + halfWidth];
                            acc += w * Unsafe.Add(ref sRef, sBase + centre + k);
                            weightSum += w;
                        }
                        Unsafe.Add(ref dRef, dBase + ot) = (float)(weightSum > 0.0 ? acc / weightSum : 0.0);
                    }
                }
                return result;
            }

            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst));
                for (int row = 0; row < leading; row++)
                {
                    int sBase = row * tIn, dBase = row * tOut;
                    for (int ot = 0; ot < tOut; ot++)
                    {
                        long num = (long)ot * down;
                        int centre = (int)(num / up);
                        double frac = (double)(num % up) / up;
                        int kMin = Math.Max(-halfWidth, -centre);
                        int kMax = Math.Min(halfWidth, tIn - 1 - centre);
                        double acc = 0.0;
                        double weightSum = 0.0;
                        for (int k = kMin; k <= kMax; k++)
                        {
                            double w = Sinc((k - frac) * cutoff) * hannTable[k + halfWidth];
                            acc += w * Unsafe.Add(ref sRef, sBase + centre + k);
                            weightSum += w;
                        }
                        Unsafe.Add(ref dRef, dBase + ot) = weightSum > 0.0 ? acc / weightSum : 0.0;
                    }
                }
                return result;
            }

            for (int row = 0; row < leading; row++)
            {
                int sBase = row * tIn, dBase = row * tOut;
                for (int ot = 0; ot < tOut; ot++)
                {
                    // Exact position: ot*down/up as an integer centre and a fraction (the GPU kernels do the same), so a
                    // position just below an integer can never round up and shift the window by a sample.
                    long num = (long)ot * down;
                    int centre = (int)(num / up);
                    double frac = (double)(num % up) / up;
                    double acc = 0;
                    double weightSum = 0;
                    for (int k = -halfWidth; k <= halfWidth; k++)
                    {
                        int idx = centre + k;
                        if (idx < 0 || idx >= tIn) continue;
                        double t = (k - frac) * cutoff;
                        double w = Sinc(t) * hannTable[k + halfWidth];
                        acc += w * ops.ToDouble(src[sBase + idx]);
                        weightSum += w;
                    }
                    dst[dBase + ot] = ops.FromDouble(weightSum > 0 ? acc / weightSum : 0);
                }
            }
            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(hannTable);
        }
    }

    /// <summary>net471 doesn't have Math.Log1p; fall back to ln(1+x).</summary>
    private static double Log1pFallback(double x) => Math.Log(1.0 + x);

    private static double Sinc(double x)
    {
        // Same near-zero form as the GPU kernels (Taylor series below |pi x| = 1e-3), so a tap almost exactly on the
        // source position is weighted identically on every engine.
        double px = Math.PI * x;
        if (Math.Abs(px) < 1e-3) return 1.0 - px * px / 6.0;
        return Math.Sin(px) / px;
    }

    private static double Hann(int k, int halfWidth)
    {
        double n = k + halfWidth;
        int N = 2 * halfWidth;
        return 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * n / N);
    }

    [MethodImpl(Hot)]
    private static int Gcd(int a, int b)
    {
        while (b != 0) { int t = b; b = a % b; a = t; }
        return a;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> PitchShift<T>(Tensor<T> waveform, int sampleRate, double nSteps,
        int nFft = 512, int hopLength = 128)
    {
        if (waveform == null) throw new ArgumentNullException(nameof(waveform));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { waveform },
                engine => engine.PitchShift(waveform, sampleRate, nSteps, nFft, hopLength));
        // Semitone ratio.
        double rate = Math.Pow(2.0, nSteps / 12.0);
        // Time-stretch by 1/rate so pitch shifts when resampled back.
        var stretched = TimeStretch(waveform, 1.0 / rate, nFft, hopLength);
        // Resample by rate (back to original sample rate) — conceptually.
        int origRate = sampleRate;
        int newRate = (int)Math.Round(sampleRate * rate);
        return Resample(stretched, newRate, origRate);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TimeStretch<T>(Tensor<T> waveform, double rate,
        int nFft = 512, int hopLength = 128)
    {
        if (waveform == null) throw new ArgumentNullException(nameof(waveform));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { waveform }, engine => engine.TimeStretch(waveform, rate, nFft, hopLength));
        if (rate <= 0) throw new ArgumentException("rate must be positive.");
        if (nFft < 2) throw new ArgumentException("nFft must be at least 2 (Hann window divides by nFft−1).");
        if (hopLength <= 0) throw new ArgumentException("hopLength must be positive.");
        if (Math.Abs(rate - 1.0) < 1e-12) return waveform.Clone();
        int winLength = nFft;
        var window = new Tensor<T>(new int[] { winLength });
        // Hann window.
        var ops = MathHelper.GetNumericOperations<T>();
        using var wSpanLease = window.LeaseWritable();
        var wSpan = wSpanLease.Span;
        for (int i = 0; i < winLength; i++)
            wSpan[i] = ops.FromDouble(0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / (winLength - 1)));

        // The phase vocoder below rebuilds the output on the host, so STFT's tape edges would only pin the spectrogram.
        Tensor<T> mag, phase;
        using (new NoGradScope<T>())
            STFT(waveform, nFft, hopLength, window, center: true, out mag, out phase);
        // Phase vocoder: remap time axis with linear interpolation, update
        // phase by accumulating the phase difference scaled by the time
        // stretch. Operates on the (last-frame, freq) sub-axes.
        // STFT returns [.., numFreqs, numFrames] — frequency is the OUTER of the two spectral axes
        // and time is the contiguous inner one.
        //
        // This previously read nFrames = mag._shape[^2] and nFreq = mag._shape[^1], i.e. it took the
        // FREQUENCY count as the frame count and vice versa. The vocoder therefore interpolated along
        // the frequency axis and accumulated phase across adjacent frequency BINS, where a phase
        // vocoder must interpolate along time and accumulate across time FRAMES. The op was not a
        // slightly-wrong time stretch, it was non-functional: a 500 Hz sine came out with a dominant
        // frequency of 0.0 Hz (no tonal content), and rate < 1 threw ArgumentOutOfRangeException
        // because the transposed output shape disagreed with what ISTFT expected. Pinned by
        // TimeStretchSemanticsTests.
        int rank = mag.Rank;
        int nFreq = mag._shape[rank - 2];
        int nFrames = mag._shape[rank - 1];
        int leading = mag.Length / (nFrames * nFreq);
        int outFrames = (int)Math.Floor(nFrames / rate);
        if (outFrames < 1) outFrames = 1;

        // The TIME axis is the last one, so that is the axis whose length changes.
        var newShape = (int[])mag._shape.Clone();
        newShape[rank - 1] = outFrames;
        var newMag = new Tensor<T>(newShape);
        var newPhase = new Tensor<T>(newShape);

        using var mSpanLease = mag.Lease();
        var mSpan = mSpanLease.Span;
        using var pSpanLease = phase.Lease();
        var pSpan = pSpanLease.Span;
        using var nmSpanLease = newMag.LeaseWritable();
        var nmSpan = nmSpanLease.Span;
        using var npSpanLease = newPhase.LeaseWritable();
        var npSpan = npSpanLease.Span;

        for (int b = 0; b < leading; b++)
        {
            int stride = nFreq * nFrames;
            int outStride = nFreq * outFrames;
            // One phase accumulator per frequency bin, advanced along time.
            var accPhase = new double[nFreq];
            for (int t = 0; t < outFrames; t++)
            {
                double srcT = t * rate;
                int t0 = (int)Math.Floor(srcT);
                if (t0 > nFrames - 1) t0 = nFrames - 1;
                int t1 = Math.Min(t0 + 1, nFrames - 1);
                double frac = srcT - t0;
                for (int f = 0; f < nFreq; f++)
                {
                    int row = b * stride + f * nFrames;
                    double m0 = ops.ToDouble(mSpan[row + t0]);
                    double m1 = ops.ToDouble(mSpan[row + t1]);
                    double m = (1 - frac) * m0 + frac * m1;
                    nmSpan[b * outStride + f * outFrames + t] = ops.FromDouble(m);
                    double dp = 0;
                    if (t0 + 1 < nFrames)
                    {
                        dp = ops.ToDouble(pSpan[row + t0 + 1]) - ops.ToDouble(pSpan[row + t0]);
                        // Wrap dp to [-pi, pi).
                        dp -= 2 * Math.PI * Math.Round(dp / (2 * Math.PI));
                    }
                    accPhase[f] += dp;
                    npSpan[b * outStride + f * outFrames + t] = ops.FromDouble(accPhase[f]);
                }
            }
        }

        int targetLen = (int)Math.Round(waveform._shape[waveform.Rank - 1] / rate);

        // Suppressed: ISTFT records on the tape (issue #905 item 2), but TimeStretch builds its
        // phase by an unrecorded accumulation loop above, so a recorded synthesis here would hand
        // back a gradient that ignores everything this op actually did. TimeStretch stays in
        // NonDifferentiableOps and its internals must agree.
        using (new NoGradScope<T>())
        {
            return ISTFT(newMag, newPhase, nFft, hopLength, window, center: true, length: targetLen);
        }
    }
}
