// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CPU reference implementations of the geometry / sampling ops added by
// Issue #217: Interpolate (6 modes × 1D/2D/3D), PadNd (4 modes × any rank),
// GridSample (bilinear / nearest / bicubic × zeros / border / reflection
// × align_corners), AffineGrid3D. The pre-existing narrow
// GridSample(input, grid) and AffineGrid(theta, H, W) APIs stay as
// torchvision-default shims that route through here.

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    // ========================================================================
    // Interpolate
    // ========================================================================

    /// <inheritdoc/>
    public virtual Tensor<T> Interpolate<T>(Tensor<T> input, int[] sizes, InterpolateMode mode, bool alignCorners = false)
    {
        var outputShape = ValidateInterpolate(input, sizes, mode);

        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
        {
            var capturedInput = input;
            var capturedSizes = (int[])sizes.Clone();
            var capturedMode = mode;
            var capturedAlignCorners = alignCorners;
            return scope.RecordUnary(
                LazyNodeType.Custom,
                "Interpolate",
                input,
                outputShape,
                (eng, output) =>
                {
                    var replayed = eng.Interpolate(
                        capturedInput, capturedSizes, capturedMode, capturedAlignCorners);
                    DirectGpuTensorEngine.CopyResultInto(eng, replayed, output);
                },
                BackwardFunctions<T>.InterpolateBackward,
                new object[] { mode, alignCorners });
        }

        var result = InterpolateImpl(input, sizes, mode, alignCorners);
        AiDotNet.Tensors.Engines.Autodiff.DifferentiableOps.RecordUnary(
            "Interpolate", result, input,
            AiDotNet.Tensors.Engines.Autodiff.BackwardFunctions<T>.InterpolateBackward,
            new object[] { mode, alignCorners });
        return result;
    }

    private Tensor<T> InterpolateImpl<T>(Tensor<T> input, int[] sizes, InterpolateMode mode, bool alignCorners)
    {
        var outShape = ValidateInterpolate(input, sizes, mode);
        var output = AutoTensorCache.RentOrAllocate<T>(outShape);
        if (input.Length == 0 || output.Length == 0)
        {
            if (output.Length > 0)
                output.AsWritableSpan().Clear();
            return output;
        }
        if (InterpolateKernels.Handles(mode) && InterpolateKernels.TryForward(input, output, mode, alignCorners)) return output;

        var ops = MathHelper.GetNumericOperations<T>();
        switch (mode)
        {
            case InterpolateMode.Nearest:
                InterpolateNearest(input, output, alignCorners: false);
                break;
            case InterpolateMode.Linear:
            case InterpolateMode.Bilinear:
            case InterpolateMode.Trilinear:
                InterpolateLinearFamily(input, output, alignCorners, ops);
                break;
            case InterpolateMode.Bicubic:
                InterpolateBicubic2D(input, output, alignCorners, ops);
                break;
            case InterpolateMode.Area:
                InterpolateArea(input, output, ops);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mode));
        }
        return output;
    }

    [MethodImpl(Hot)]
    private static int[] ValidateInterpolate<T>(Tensor<T> input, int[] sizes, InterpolateMode mode)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (sizes is null) throw new ArgumentNullException(nameof(sizes));
        if (input.Rank < 3)
            throw new ArgumentException("Interpolate requires rank >= 3 ([N, C, ...] where ... is 1/2/3 spatial dims).");

        int spatialRank = input.Rank - 2;
        if (sizes.Length != spatialRank)
            throw new ArgumentException($"sizes length ({sizes.Length}) must equal spatial rank ({spatialRank}).");
        ValidateMode(mode, spatialRank);

        var outputShape = (int[])input._shape.Clone();
        for (int i = 0; i < spatialRank; i++)
        {
            if (sizes[i] <= 0) throw new ArgumentException("sizes must be positive.");
            outputShape[2 + i] = sizes[i];
        }
        return outputShape;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> InterpolateByScale<T>(Tensor<T> input, double[] scaleFactors, InterpolateMode mode, bool alignCorners = false)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (scaleFactors is null) throw new ArgumentNullException(nameof(scaleFactors));
        int spatialRank = input.Rank - 2;
        if (scaleFactors.Length != spatialRank)
            throw new ArgumentException($"scaleFactors length ({scaleFactors.Length}) must equal spatial rank ({spatialRank}).");
        var sizes = new int[spatialRank];
        for (int i = 0; i < spatialRank; i++)
        {
            if (!(scaleFactors[i] > 0))
                throw new ArgumentException("scaleFactors must be positive.");
            sizes[i] = (int)Math.Floor(input._shape[2 + i] * scaleFactors[i]);
            if (sizes[i] < 1) sizes[i] = 1;
        }
        // Interpolate records itself; InterpolateByScale is a pure delegator.
        return Interpolate(input, sizes, mode, alignCorners);
    }

    private static void ValidateMode(InterpolateMode mode, int spatialRank)
    {
        bool ok = mode switch
        {
            InterpolateMode.Nearest => true,
            InterpolateMode.Area => true,
            InterpolateMode.Linear => spatialRank == 1,
            InterpolateMode.Bilinear => spatialRank == 2,
            InterpolateMode.Bicubic => spatialRank == 2,
            InterpolateMode.Trilinear => spatialRank == 3,
            _ => false,
        };
        if (!ok)
            throw new ArgumentException($"Mode {mode} is not valid for spatial rank {spatialRank}.");
    }

    /// <summary>
    /// Nearest-neighbour interpolation — shared across 1D/2D/3D via
    /// per-axis index rounding. Matches PyTorch's <c>mode='nearest'</c>
    /// which uses <c>floor</c> (not rounding) of the fractional source
    /// coordinate.
    /// </summary>
    [MethodImpl(Hot)]
    private static void InterpolateNearest<T>(Tensor<T> input, Tensor<T> output, bool alignCorners)
    {
        int rank = input.Rank;
        int N = input._shape[0], C = input._shape[1];
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        int spatial = rank - 2;

        // Pre-compute per-axis floor-scale factors (input / output). We
        // iterate linearly over output and compute source offset.
        var srcDims = new int[spatial]; var dstDims = new int[spatial];
        for (int i = 0; i < spatial; i++) { srcDims[i] = input._shape[2 + i]; dstDims[i] = output._shape[2 + i]; }

        int dstSpatialCount = 1;
        for (int i = 0; i < spatial; i++) dstSpatialCount *= dstDims[i];
        int srcSpatialCount = 1;
        for (int i = 0; i < spatial; i++) srcSpatialCount *= srcDims[i];

        var dstIdx = new int[spatial];
        var srcStride = new int[spatial];
        srcStride[spatial - 1] = 1;
        for (int i = spatial - 2; i >= 0; i--) srcStride[i] = srcStride[i + 1] * srcDims[i + 1];

        for (int n = 0; n < N; n++)
        for (int c = 0; c < C; c++)
        {
            int srcBase = (n * C + c) * srcSpatialCount;
            int dstBase = (n * C + c) * dstSpatialCount;
            // Iterate output spatial.
            for (int k = 0; k < dstSpatialCount; k++)
            {
                int tmp = k;
                for (int i = spatial - 1; i >= 0; i--)
                {
                    dstIdx[i] = tmp % dstDims[i];
                    tmp /= dstDims[i];
                }
                int srcOff = 0;
                for (int i = 0; i < spatial; i++)
                {
                    double s = dstDims[i] > 1
                        ? (double)dstIdx[i] * srcDims[i] / dstDims[i]
                        : 0.0;
                    int si = (int)Math.Floor(s);
                    if (si >= srcDims[i]) si = srcDims[i] - 1;
                    srcOff += si * srcStride[i];
                }
                dst[dstBase + k] = src[srcBase + srcOff];
            }
        }
    }

    /// <summary>
    /// Linear-family interpolation (linear 1D / bilinear 2D / trilinear 3D).
    /// Shared implementation: each output sample mixes 2^spatial source
    /// corners via multilinear weights. align_corners controls the mapping
    /// between output and source index — align_corners=true stretches so
    /// corners coincide; align_corners=false treats pixels as points
    /// (torchvision default).
    /// </summary>
    private static void InterpolateLinearFamily<T>(Tensor<T> input, Tensor<T> output, bool alignCorners, Interfaces.INumericOperations<T> ops)
    {
        int spatial = input.Rank - 2;
        int N = input._shape[0], C = input._shape[1];
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;

        var srcDims = new int[spatial]; var dstDims = new int[spatial];
        for (int i = 0; i < spatial; i++) { srcDims[i] = input._shape[2 + i]; dstDims[i] = output._shape[2 + i]; }
        var srcStride = new int[spatial];
        srcStride[spatial - 1] = 1;
        for (int i = spatial - 2; i >= 0; i--) srcStride[i] = srcStride[i + 1] * srcDims[i + 1];
        int srcSpatial = 1; for (int i = 0; i < spatial; i++) srcSpatial *= srcDims[i];
        int dstSpatial = 1; for (int i = 0; i < spatial; i++) dstSpatial *= dstDims[i];
        int corners = 1 << spatial;

        var lo = new int[spatial]; var hi = new int[spatial]; var frac = new double[spatial];
        var dstIdx = new int[spatial];

        for (int n = 0; n < N; n++)
        for (int c = 0; c < C; c++)
        {
            int srcBase = (n * C + c) * srcSpatial;
            int dstBase = (n * C + c) * dstSpatial;
            for (int k = 0; k < dstSpatial; k++)
            {
                int tmp = k;
                for (int i = spatial - 1; i >= 0; i--) { dstIdx[i] = tmp % dstDims[i]; tmp /= dstDims[i]; }
                // Per-axis fractional source coord.
                for (int i = 0; i < spatial; i++)
                {
                    double s = SourceCoordinate(dstIdx[i], dstDims[i], srcDims[i], alignCorners);
                    int l = (int)Math.Floor(s);
                    if (l < 0) l = 0;
                    int h = l + 1;
                    if (h >= srcDims[i]) { h = srcDims[i] - 1; l = Math.Min(l, h); }
                    lo[i] = l; hi[i] = h; frac[i] = s - l;
                    if (frac[i] < 0) frac[i] = 0;
                    if (frac[i] > 1) frac[i] = 1;
                }

                double acc = 0.0;
                for (int corner = 0; corner < corners; corner++)
                {
                    int srcOff = 0;
                    double weight = 1.0;
                    for (int i = 0; i < spatial; i++)
                    {
                        bool takeHi = ((corner >> i) & 1) == 1;
                        srcOff += (takeHi ? hi[i] : lo[i]) * srcStride[i];
                        weight *= takeHi ? frac[i] : (1.0 - frac[i]);
                    }
                    acc += weight * ops.ToDouble(src[srcBase + srcOff]);
                }
                dst[dstBase + k] = ops.FromDouble(acc);
            }
        }
    }

    private static double SourceCoordinate(int dstIdx, int dstSize, int srcSize, bool alignCorners)
    {
        if (dstSize <= 1) return 0.0;
        return alignCorners
            ? (double)dstIdx * (srcSize - 1) / (dstSize - 1)
            // pixel-centre convention (torchvision default): map output centre
            // to corresponding source centre.
            : ((dstIdx + 0.5) * srcSize / dstSize) - 0.5;
    }

    /// <summary>
    /// Bicubic 2D. Uses the torchvision Catmull-Rom cubic kernel
    /// (a = -0.75), separable along H and W. Clamps out-of-range source
    /// indices to the boundary rather than zero-padding, matching
    /// torchvision's behaviour.
    /// </summary>
    private static void InterpolateBicubic2D<T>(Tensor<T> input, Tensor<T> output, bool alignCorners, Interfaces.INumericOperations<T> ops)
    {
        if (typeof(T) == typeof(float)) { InterpolateBicubic2DFloat(input, output, alignCorners); return; }
        if (typeof(T) == typeof(double)) { InterpolateBicubic2DDouble(input, output, alignCorners); return; }

        int N = input._shape[0], C = input._shape[1];
        int H = input._shape[2], W = input._shape[3];
        int outH = output._shape[2], outW = output._shape[3];
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        Span<double> wy = stackalloc double[4];
        Span<double> wx = stackalloc double[4];

        for (int n = 0; n < N; n++)
        for (int c = 0; c < C; c++)
        {
            int srcBase = (n * C + c) * H * W;
            int dstBase = (n * C + c) * outH * outW;
            for (int y = 0; y < outH; y++)
            {
                double sy = SourceCoordinate(y, outH, H, alignCorners);
                int y0 = (int)Math.Floor(sy);
                double ty = sy - y0;
                CubicWeightsInto(ty, wy);
                for (int x = 0; x < outW; x++)
                {
                    double sx = SourceCoordinate(x, outW, W, alignCorners);
                    int x0 = (int)Math.Floor(sx);
                    double tx = sx - x0;
                    CubicWeightsInto(tx, wx);
                    double acc = 0.0;
                    for (int yy = 0; yy < 4; yy++)
                    {
                        int yi = ClampInt(y0 - 1 + yy, 0, H - 1);
                        double rowAcc = 0.0;
                        for (int xx = 0; xx < 4; xx++)
                        {
                            int xi = ClampInt(x0 - 1 + xx, 0, W - 1);
                            rowAcc += wx[xx] * ops.ToDouble(src[srcBase + yi * W + xi]);
                        }
                        acc += wy[yy] * rowAcc;
                    }
                    dst[dstBase + y * outW + x] = ops.FromDouble(acc);
                }
            }
        }
    }

    private static void CubicWeightsInto(double t, Span<double> dst)
    {
        const double a = -0.75;
        dst[0] = CubicKernel(1.0 + t, a);
        dst[1] = CubicKernel(t, a);
        dst[2] = CubicKernel(1.0 - t, a);
        dst[3] = CubicKernel(2.0 - t, a);
    }

    private static void CubicWeightDerivativesInto(double t, Span<double> dst)
    {
        const double a = -0.75;
        dst[0] = CubicKernelDerivative(1.0 + t, a);
        dst[1] = CubicKernelDerivative(t, a);
        dst[2] = -CubicKernelDerivative(1.0 - t, a);
        dst[3] = -CubicKernelDerivative(2.0 - t, a);
    }

    /// <summary>Catmull-Rom cubic (a = −0.75), the torchvision default.</summary>
    private static double[] CubicWeights(double t)
    {
        // Kernel evaluated at offsets {1+t, t, 1-t, 2-t}.
        const double a = -0.75;
        double t1 = 1.0 + t, t2 = t, t3 = 1.0 - t, t4 = 2.0 - t;
        return new[]
        {
            CubicKernel(t1, a),
            CubicKernel(t2, a),
            CubicKernel(t3, a),
            CubicKernel(t4, a),
        };
    }

    private static double CubicKernel(double d, double a)
    {
        double ad = Math.Abs(d);
        if (ad < 1.0) return ((a + 2.0) * ad - (a + 3.0)) * ad * ad + 1.0;
        if (ad < 2.0) return a * ((ad - 5.0) * ad + 8.0) * ad - 4.0 * a;
        return 0.0;
    }

    /// <summary>
    /// Area interpolation — each output cell is a weighted average of
    /// every source pixel it covers, where the weight is the fractional
    /// overlap of the output cell onto that source pixel. This matches
    /// torchvision's adaptive_avg_pool semantics on non-integer scales.
    /// </summary>
    private static void InterpolateArea<T>(Tensor<T> input, Tensor<T> output, Interfaces.INumericOperations<T> ops)
    {
        int spatial = input.Rank - 2;
        int N = input._shape[0], C = input._shape[1];
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;

        var srcDims = new int[spatial]; var dstDims = new int[spatial];
        for (int i = 0; i < spatial; i++) { srcDims[i] = input._shape[2 + i]; dstDims[i] = output._shape[2 + i]; }
        var srcStride = new int[spatial];
        srcStride[spatial - 1] = 1;
        for (int i = spatial - 2; i >= 0; i--) srcStride[i] = srcStride[i + 1] * srcDims[i + 1];
        int srcSpatial = 1; for (int i = 0; i < spatial; i++) srcSpatial *= srcDims[i];
        int dstSpatial = 1; for (int i = 0; i < spatial; i++) dstSpatial *= dstDims[i];

        var dstIdx = new int[spatial];
        var loI = new int[spatial]; var hiI = new int[spatial];
        var loF = new double[spatial]; var hiF = new double[spatial];

        for (int n = 0; n < N; n++)
        for (int c = 0; c < C; c++)
        {
            int srcBase = (n * C + c) * srcSpatial;
            int dstBase = (n * C + c) * dstSpatial;
            for (int k = 0; k < dstSpatial; k++)
            {
                int tmp = k;
                for (int i = spatial - 1; i >= 0; i--) { dstIdx[i] = tmp % dstDims[i]; tmp /= dstDims[i]; }
                double totalArea = 1.0;
                for (int i = 0; i < spatial; i++)
                {
                    loF[i] = (double)dstIdx[i] * srcDims[i] / dstDims[i];
                    hiF[i] = (double)(dstIdx[i] + 1) * srcDims[i] / dstDims[i];
                    loI[i] = (int)Math.Floor(loF[i]);
                    hiI[i] = Math.Max(loI[i] + 1, (int)Math.Ceiling(hiF[i]));
                    if (hiI[i] > srcDims[i]) hiI[i] = srcDims[i];
                    totalArea *= (hiF[i] - loF[i]);
                }
                double acc = 0.0;
                WeightedRegion(src, srcBase, srcStride, loI, hiI, loF, hiF, spatial, ops,
                    ref acc, new int[spatial], 0, 1.0);
                dst[dstBase + k] = ops.FromDouble(totalArea > 0 ? acc / totalArea : 0);
            }
        }
    }

    /// <summary>
    /// Recursive overlap-weighted sum. Each source texel contributes
    /// <c>Π overlap_i</c> where <c>overlap_i = min(hiF, i+1) − max(loF, i)</c>
    /// along each spatial axis. Boundary texels therefore contribute
    /// only their fractional coverage, which is what "area" interpolation
    /// actually means.
    /// </summary>
    private static void WeightedRegion<T>(ReadOnlySpan<T> src, int srcBase, int[] stride,
        int[] lo, int[] hi, double[] loF, double[] hiF, int spatial, Interfaces.INumericOperations<T> ops,
        ref double acc, int[] coord, int axis, double weightSoFar)
    {
        if (axis == spatial)
        {
            int off = 0;
            for (int i = 0; i < spatial; i++) off += coord[i] * stride[i];
            acc += weightSoFar * ops.ToDouble(src[srcBase + off]);
            return;
        }
        for (int i = lo[axis]; i < hi[axis]; i++)
        {
            double overlap = Math.Max(0.0, Math.Min(hiF[axis], i + 1.0) - Math.Max(loF[axis], i));
            if (overlap <= 0) continue;
            coord[axis] = i;
            WeightedRegion(src, srcBase, stride, lo, hi, loF, hiF, spatial, ops,
                ref acc, coord, axis + 1, weightSoFar * overlap);
        }
    }

    // ========================================================================
    // PadNd
    // ========================================================================

    /// <inheritdoc/>
    public virtual Tensor<T> PadNd<T>(Tensor<T> input, int[] pad, PadMode mode, T value = default!)
    {
        if (TryRecordCompiledOp("PadNd", new Tensor<T>?[] { input }, e => e.PadNd(input, pad, mode, value), out var compiledNode))
            return compiledNode;
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (pad is null) throw new ArgumentNullException(nameof(pad));
        if (GraphMode.IsInferenceTrace)
        {
            var capturedPad = (int[])pad.Clone();
            return CaptureInferenceKernel(
                new[] { input }, engine => engine.PadNd(input, capturedPad, mode, value));
        }
        var result = PadNdImpl(input, pad, mode, value);
        AiDotNet.Tensors.Engines.Autodiff.DifferentiableOps.RecordUnary(
            "PadNd", result, input,
            AiDotNet.Tensors.Engines.Autodiff.BackwardFunctions<T>.PadNdBackward,
            new object[] { (int[])pad.Clone(), mode });
        return result;
    }

    private Tensor<T> PadNdImpl<T>(Tensor<T> input, int[] pad, PadMode mode, T value = default!)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (pad is null) throw new ArgumentNullException(nameof(pad));
        if ((pad.Length & 1) != 0)
            throw new ArgumentException("pad length must be even (before/after pairs).");
        int padAxes = pad.Length / 2;
        if (padAxes > input.Rank)
            throw new ArgumentException($"pad covers {padAxes} axes but input has only {input.Rank}.");

        // PyTorch's pad order is innermost-first. Convert to per-axis (before, after)
        // from axis 0 to rank-1. Axes 0..rank-padAxes-1 get (0, 0).
        var before = new int[input.Rank];
        var after = new int[input.Rank];
        for (int i = 0; i < padAxes; i++)
        {
            int axis = input.Rank - 1 - i;
            before[axis] = pad[i * 2];
            after[axis] = pad[i * 2 + 1];
            if (before[axis] < 0 || after[axis] < 0)
                throw new ArgumentException("pad amounts must be non-negative.");
        }

        var outShape = new int[input.Rank];
        for (int i = 0; i < input.Rank; i++)
            outShape[i] = input._shape[i] + before[i] + after[i];
        var output = new Tensor<T>(outShape);
        if (output.Length == 0) return output;

        using var dstLease = output.LeaseArray();
        using var srcLease = input.LeaseReadRealized();
        var src = ReadOnlyKernelArray.Of(srcLease.Memory);
        var dst = dstLease.Array;
        int rank = input.Rank;
        var srcStride = ComputeRowMajorStrides(input._shape);
        var dstStride = ComputeRowMajorStrides(outShape);

        if (mode == PadMode.Constant)
        {
            dst.AsSpan(0, output.Length).Fill(value);
            StridedCopy.Copy(src, 0, srcStride, dst, OffsetOf(before, dstStride), dstStride, input._shape);
            return output;
        }

        // Every axis maps on its own, so a row needs one offset, and only its padding is looked up value by value.
        var map = PadSourceOffsets(input._shape, outShape, before, mode);
        int width = outShape[rank - 1], inner = input._shape[rank - 1], left = before[rank - 1];
        var lastAxis = map[rank - 1];
        CpuParallelSettings.ParallelForOrSerial(0, output.Length / width, output.Length, row =>
        {
            int from = PadRowOffset(map, outShape, row), to = row * width;
            for (int i = 0; i < left; i++) dst[to + i] = src[from + lastAxis[i]];
            Array.Copy(src, from, dst, to + left, inner);
            for (int i = left + inner; i < width; i++) dst[to + i] = src[from + lastAxis[i]];
        }, deterministicSafe: true);

        return output;
    }

    /// <summary>For every axis, the source offset each output position reads (only for the modes that repeat values).</summary>
    internal static int[][] PadSourceOffsets(int[] shape, int[] paddedShape, int[] before, PadMode mode)
    {
        var strides = ComputeRowMajorStrides(shape);
        var map = new int[shape.Length][];
        for (int axis = 0; axis < shape.Length; axis++)
        {
            map[axis] = new int[paddedShape[axis]];
            for (int i = 0; i < map[axis].Length; i++)
            {
                int local = i - before[axis];
                if (local < 0 || local >= shape[axis]) local = MapBoundary(local, shape[axis], mode);
                map[axis][i] = local * strides[axis];
            }
        }

        return map;
    }

    /// <summary>The source offset of the first value of an output row, padding of the last axis left out.</summary>
    internal static int PadRowOffset(int[][] map, int[] paddedShape, int row)
    {
        int offset = 0;
        for (int axis = map.Length - 2; axis >= 0; axis--)
        {
            offset += map[axis][row % paddedShape[axis]];
            row /= paddedShape[axis];
        }

        return offset;
    }

    private static int MapBoundary(int idx, int extent, PadMode mode)
    {
        // Zero-sized axis: every remapped index collapses to 0 (the
        // alternative is undefined modulo-by-zero).
        if (extent <= 0) return 0;
        switch (mode)
        {
            case PadMode.Replicate:
                if (idx < 0) return 0;
                if (idx >= extent) return extent - 1;
                return idx;
            case PadMode.Reflect:
            {
                // Reflect without repeating the boundary pixel (pytorch
                // default). Period = 2*(extent-1).
                if (extent == 1) return 0;
                int period = 2 * (extent - 1);
                int r = ((idx % period) + period) % period;
                return r < extent ? r : period - r;
            }
            case PadMode.Circular:
            {
                int r = ((idx % extent) + extent) % extent;
                return r;
            }
            default:
                return 0;
        }
    }

    // ========================================================================
    // GridSample (extended) + AffineGrid3D
    // ========================================================================

    /// <inheritdoc/>
    public virtual Tensor<T> GridSample<T>(Tensor<T> input, Tensor<T> grid,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners)
    {
        if (input.Rank != 4) throw new ArgumentException("GridSample expects NCHW input [N, C, H, W].");
        if (grid.Rank != 4 || grid._shape[3] != 2) throw new ArgumentException("grid must be [N, outH, outW, 2].");
        if (input._shape[0] != grid._shape[0]) throw new ArgumentException("batch dim of input and grid must match.");

        // Compiled training: the same input/grid edges as the tape records below, as a lazy node.
        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
        {
            var capturedInput = input;
            var capturedGrid = grid;
            return scope.RecordBinary(LazyNodeType.Custom, "GridSample", input, grid,
                new[] { input._shape[0], input._shape[1], grid._shape[1], grid._shape[2] },
                (eng, output) =>
                {
                    var replayed = eng.GridSample(capturedInput, capturedGrid, mode, padding, alignCorners);
                    DirectGpuTensorEngine.CopyResultInto(eng, replayed, output);
                },
                BackwardFunctions<T>.GridSampleModeBackward,
                new object[] { (int)mode, (int)padding, alignCorners });
        }

        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        int outH = grid._shape[1], outW = grid._shape[2];
        var output = new Tensor<T>(new[] { N, C, outH, outW });
        if (output.Length == 0) return output;

        if (typeof(T) == typeof(float))
        {
            GridSampleFloat(input, grid, output, mode, padding, alignCorners);
            DifferentiableOps.RecordBinary("GridSample", output, input, grid,
                BackwardFunctions<T>.GridSampleModeBackward,
                savedState: new object[] { (int)mode, (int)padding, alignCorners });
            return output;
        }
        if (typeof(T) == typeof(double))
        {
            GridSampleDouble(input, grid, output, mode, padding, alignCorners);
            DifferentiableOps.RecordBinary("GridSample", output, input, grid,
                BackwardFunctions<T>.GridSampleModeBackward,
                savedState: new object[] { (int)mode, (int)padding, alignCorners });
            return output;
        }

        var ops = MathHelper.GetNumericOperations<T>();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var gLease = grid.Lease();
        var g = gLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        Span<int> tx = stackalloc int[4];
        Span<int> ty = stackalloc int[4];
        Span<double> wx = stackalloc double[4];
        Span<double> wy = stackalloc double[4];
        Span<double> dwx = stackalloc double[4];
        Span<double> dwy = stackalloc double[4];

        for (int point = 0; point < N * outH * outW; point++)
        {
            int n = point / (outH * outW), oy = point / outW % outH, ox = point % outW;
            int gOff = point * 2;
            double gx = ops.ToDouble(g[gOff]);
            double gy = ops.ToDouble(g[gOff + 1]);
            // Normalised [-1, 1] -> fractional source index.
            double sx = NormalizedToPixel(gx, W, alignCorners);
            double sy = NormalizedToPixel(gy, H, alignCorners);
            if (!GridPointSamples(sx) || !GridPointSamples(sy))
            {
                // #1134: a NaN, infinite or out-of-int-range point samples nothing, in every mode and padding.
                for (int c = 0; c < C; c++) dst[((n * C + c) * outH + oy) * outW + ox] = ops.Zero;
                continue;
            }

            int taps = GridAxisTaps(sx, W, mode, padding, alignCorners, tx, wx, dwx);
            GridAxisTaps(sy, H, mode, padding, alignCorners, ty, wy, dwy);
            for (int c = 0; c < C; c++)
            {
                int plane = (n * C + c) * H;
                double acc = 0.0;
                for (int j = 0; j < taps; j++)
                {
                    if (ty[j] < 0) continue;
                    int row = (plane + ty[j]) * W;
                    double rowAcc = 0.0;
                    for (int i = 0; i < taps; i++)
                        if (tx[i] >= 0) rowAcc += wx[i] * ops.ToDouble(src[row + tx[i]]);
                    acc += wy[j] * rowAcc;
                }
                dst[((n * C + c) * outH + oy) * outW + ox] = ops.FromDouble(acc);
            }
        }

        // Tape registration. This overload previously recorded NOTHING, so a mode-aware GridSample
        // produced no gradient for either operand while the narrow overload produced both.
        //
        // The sampling parameters are forwarded so the backward uses the mode-aware
        // GridSampleBackwardInput/Grid entry points, which differentiate every mode, padding and
        // align_corners convention this forward supports.
        DifferentiableOps.RecordBinary("GridSample", output, input, grid,
            BackwardFunctions<T>.GridSampleModeBackward,
            savedState: new object[] { (int)mode, (int)padding, alignCorners });
        return output;
    }

    /// <summary>
    /// Normalised grid coord (range [-1, 1]) → fractional source pixel
    /// index. <paramref name="alignCorners"/> switches between the two
    /// conventions; matches torchvision.
    /// </summary>
    /// <summary>
    /// True when a source pixel coordinate can be sampled. A NaN, infinite or out-of-int-range coordinate (with room
    /// for bicubic's +-2 taps) samples nothing (#1134), the rule GridSample3D applies too: a bare (int) cast of such a
    /// value is runtime-dependent (.NET Framework gives int.MinValue, .NET 9+ saturates NaN to 0 and reads pixel 0),
    /// and PyTorch's CPU and CUDA kernels disagree with each other here.
    /// </summary>
    internal static bool GridPointSamples(double coord) => coord > -GridCoordLimit && coord < GridCoordLimit;

    private const double GridCoordLimit = int.MaxValue - 8.0;

    private static double NormalizedToPixel(double coord, int size, bool alignCorners)
    {
        if (alignCorners) return (coord + 1.0) * 0.5 * (size - 1);
        return ((coord + 1.0) * size - 1.0) * 0.5;
    }

    /// <summary>Math.Clamp isn't on net471. Inline helper.</summary>
    private static int ClampInt(int v, int lo, int hi) => v < lo ? lo : (v > hi ? hi : v);

    private static int ReflectIndex(int i, int extent)
    {
        if (extent == 1) return 0;
        int period = 2 * (extent - 1);
        int r = ((i % period) + period) % period;
        return r < extent ? r : period - r;
    }

    /// <summary>
    /// One axis of a GridSample point, as PyTorch's grid_sampler_2d computes it: the pixel each tap reads (-1 for the
    /// zero padding), its weight, and d(weight)/d(source coordinate). Returns the tap count (1, 2 or 4). The forward
    /// sums weight times pixel over these taps and the backward differentiates the same sum, so the two cannot drift.
    /// </summary>
    /// <remarks>
    /// Bilinear and Nearest pad the continuous coordinate (Border clips it to [0, S-1]; Reflection reflects it about
    /// the image edges, -0.5 and S-0.5 without alignCorners, 0 and S-1 with it, then clips), and the weights'
    /// derivative carries that mapping's slope. Bicubic pads each integer tap instead. Nearest rounds half to even,
    /// as std::nearbyint does.
    /// </remarks>
    private static int GridAxisTaps(double s, int size, GridSampleMode mode, GridSamplePadding padding,
        bool alignCorners, Span<int> idx, Span<double> w, Span<double> dw)
    {
        if (mode == GridSampleMode.Bicubic)
        {
            int x0 = (int)Math.Floor(s);
            double t = s - x0;
            CubicWeightsInto(t, w);
            CubicWeightDerivativesInto(t, dw);
            for (int k = 0; k < 4; k++) idx[k] = BicubicTap(x0 - 1 + k, size, padding, alignCorners);
            return 4;
        }

        double p = PadSourceCoordinate(s, size, padding, alignCorners, out double slope);
        if (mode == GridSampleMode.Nearest)
        {
            idx[0] = InBoundsTap((int)Math.Round(p, MidpointRounding.ToEven), size);
            w[0] = 1.0;
            dw[0] = 0.0;
            return 1;
        }

        int p0 = (int)Math.Floor(p);
        double f = p - p0;
        idx[0] = InBoundsTap(p0, size);
        idx[1] = InBoundsTap(p0 + 1, size);
        w[0] = 1.0 - f;
        w[1] = f;
        dw[0] = -slope;
        dw[1] = slope;
        return 2;
    }

    private static int InBoundsTap(int i, int size) => (uint)i < (uint)size ? i : -1;

    /// <summary>Bicubic's padded tap: PyTorch's compute_coordinates applied to an integer tap.</summary>
    private static int BicubicTap(int i, int size, GridSamplePadding padding, bool alignCorners)
    {
        switch (padding)
        {
            case GridSamplePadding.Zeros:
                return InBoundsTap(i, size);
            case GridSamplePadding.Border:
                return ClampInt(i, 0, size - 1);
            default:
                if (alignCorners) return ReflectIndex(i, size);
                // Reflection about -0.5 and S-0.5 repeats the edge pixel: period 2S.
                int period = 2 * size;
                int r = ((i % period) + period) % period;
                return r < size ? r : period - 1 - r;
        }
    }

    /// <summary>
    /// PyTorch's grid_sampler_compute_source_index for Border and Reflection, with
    /// <paramref name="slope"/> = d(result)/d(<paramref name="s"/>), its _set_grad companion. A clipped coordinate,
    /// at or past an edge, has slope 0.
    /// </summary>
    private static double PadSourceCoordinate(double s, int size, GridSamplePadding padding, bool alignCorners,
        out double slope)
    {
        slope = 1.0;
        if (padding == GridSamplePadding.Zeros) return s;
        if (padding == GridSamplePadding.Reflection)
        {
            double twiceLow = alignCorners ? 0.0 : -1.0;
            double twiceHigh = alignCorners ? 2.0 * (size - 1) : 2.0 * size - 1.0;
            if (size == 1 && alignCorners)
            {
                slope = 0.0;
                return 0.0;
            }
            double min = twiceLow / 2.0, span = (twiceHigh - twiceLow) / 2.0;
            double x = s - min;
            if (x < 0) { slope = -1.0; x = -x; }
            double extra = x % span;
            double flips = Math.Floor(x / span);
            if (flips % 2 == 0) s = extra + min;
            else { s = span - extra + min; slope = -slope; }
        }
        if (s <= 0.0) { slope = 0.0; return 0.0; }
        if (s >= size - 1) { slope = 0.0; return size - 1; }
        return s;
    }

    /// <summary>d/dt of <see cref="CubicWeights"/>: the kernel's derivative at offsets {1+t, t, 1-t, 2-t}.</summary>
    private static double[] CubicWeightDerivatives(double t)
    {
        const double a = -0.75;
        // The offsets 1+t and t grow with t; 1-t and 2-t shrink, hence the sign flip.
        return new[]
        {
            CubicKernelDerivative(1.0 + t, a),
            CubicKernelDerivative(t, a),
            -CubicKernelDerivative(1.0 - t, a),
            -CubicKernelDerivative(2.0 - t, a),
        };
    }

    /// <summary>dK/dd of <see cref="CubicKernel"/> for d &gt;= 0, which every offset CubicWeights uses is.</summary>
    private static double CubicKernelDerivative(double d, double a)
    {
        if (d < 1.0) return (3.0 * (a + 2.0) * d - 2.0 * (a + 3.0)) * d;
        if (d < 2.0) return (3.0 * a * d - 10.0 * a) * d + 8.0 * a;
        return 0.0;
    }

    /// <summary>
    /// GridSample backward for every mode and padding: the exact derivative of the mode-aware forward.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The forward is out[n,c,oy,ox] = sum over taps of w_tap(sx, sy) * in[n,c,pad(tap)]. The taps are the
    /// rounded point (Nearest), the 2x2 floor neighbourhood (Bilinear) or the 4x4 one (Bicubic). pad maps a
    /// tap to the pixel it reads: Zeros reads 0 outside the image, Border clamps the tap, Reflection
    /// reflects it. Padding acts on the integer tap, not on the coordinate, so it leaves the weights alone.
    /// </para>
    /// <para>
    /// The input gradient scatters g * w_tap to pad(tap); a Zeros tap outside the image gets nothing. The
    /// grid gradient is the sum over taps of g * dw_tap/dsx * in[pad(tap)], times dsx/dgx: (W-1)/2 with
    /// alignCorners, W/2 without (y likewise). Nearest is piecewise constant, so its grid gradient is 0, as
    /// in PyTorch. A point the forward does not sample (#1134) contributes to neither gradient.
    /// </para>
    /// </remarks>
    private static Tensor<T> GridSampleTapBackward<T>(Tensor<T> gradOutput, Tensor<T>? input, Tensor<T> grid,
        int[] inputShape, GridSampleMode mode, GridSamplePadding padding, bool alignCorners, bool wantGrid)
    {
        if (inputShape.Length != 4) throw new ArgumentException("GridSample backward expects an NCHW input shape.");
        if (grid.Rank != 4 || grid._shape[3] != 2) throw new ArgumentException("grid must be [N, outH, outW, 2].");
        int N = inputShape[0], C = inputShape[1], H = inputShape[2], W = inputShape[3];
        int outH = grid._shape[1], outW = grid._shape[2];
        if (grid._shape[0] != N || gradOutput.Rank != 4 || gradOutput._shape[0] != N || gradOutput._shape[1] != C
            || gradOutput._shape[2] != outH || gradOutput._shape[3] != outW)
            throw new ArgumentException("gradOutput must be [N, C, outH, outW] for the given input shape and grid.");

        var ops = MathHelper.GetNumericOperations<T>();
        var result = wantGrid ? new Tensor<T>((int[])grid._shape.Clone()) : new Tensor<T>((int[])inputShape.Clone());
        if (result.Length == 0 || gradOutput.Length == 0) return result;
        if (wantGrid && mode == GridSampleMode.Nearest) return result;

        if (typeof(T) == typeof(float))
            return GridSampleTapBackwardFloat(gradOutput, input, grid, result, inputShape, mode, padding, alignCorners, wantGrid);
        if (typeof(T) == typeof(double))
            return GridSampleTapBackwardDouble(gradOutput, input, grid, result, inputShape, mode, padding, alignCorners, wantGrid);

        using var goLease = gradOutput.Lease();
        var go = goLease.Span;
        using var gLease = grid.Lease();
        var g = gLease.Span;
        // The grid gradient reads the input; the input gradient reads gradOutput.
        Tensor<T> srcTensor = wantGrid
            ? input ?? throw new ArgumentNullException(nameof(input), "The grid gradient needs the forward input.")
            : gradOutput;
        using var inLease = srcTensor.Lease();
        var src = inLease.Span;
        // Accumulate in double: one pixel can receive contributions from many output points.
        var acc = new double[result.Length];

        double dsxdgx = alignCorners ? (W - 1) * 0.5 : W * 0.5;
        double dsydgy = alignCorners ? (H - 1) * 0.5 : H * 0.5;
        Span<double> wx = stackalloc double[4];
        Span<double> wy = stackalloc double[4];
        Span<double> dwx = stackalloc double[4];
        Span<double> dwy = stackalloc double[4];
        Span<int> tx = stackalloc int[4];
        Span<int> ty = stackalloc int[4];

        for (int point = 0; point < N * outH * outW; point++)
        {
            int n = point / (outH * outW), oy = point / outW % outH, ox = point % outW;
            int gOff = point * 2;
            double sx = NormalizedToPixel(ops.ToDouble(g[gOff]), W, alignCorners);
            double sy = NormalizedToPixel(ops.ToDouble(g[gOff + 1]), H, alignCorners);
            if (!GridPointSamples(sx) || !GridPointSamples(sy)) continue;

            int taps = GridAxisTaps(sx, W, mode, padding, alignCorners, tx, wx, dwx);
            GridAxisTaps(sy, H, mode, padding, alignCorners, ty, wy, dwy);

            double gradX = 0.0, gradY = 0.0;
            for (int c = 0; c < C; c++)
            {
                // No skip for a zero upstream gradient: 0 * inf must still give NaN, as in PyTorch.
                double gc = ops.ToDouble(go[((n * C + c) * outH + oy) * outW + ox]);
                int plane = (n * C + c) * H;
                for (int j = 0; j < taps; j++)
                {
                    if (ty[j] < 0) continue;
                    int row = (plane + ty[j]) * W;
                    for (int i = 0; i < taps; i++)
                    {
                        if (tx[i] < 0) continue;
                        if (wantGrid)
                        {
                            double v = gc * ops.ToDouble(src[row + tx[i]]);
                            gradX += v * dwx[i] * wy[j];
                            gradY += v * wx[i] * dwy[j];
                        }
                        else
                        {
                            acc[row + tx[i]] += gc * wx[i] * wy[j];
                        }
                    }
                }
            }
            if (wantGrid)
            {
                acc[gOff] = gradX * dsxdgx;
                acc[gOff + 1] = gradY * dsydgy;
            }
        }

        using var outLease = result.LeaseWritable();
        var dst = outLease.Span;
        for (int i = 0; i < acc.Length; i++) dst[i] = ops.FromDouble(acc[i]);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> GridSampleBackwardInput<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners)
    {
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (grid is null) throw new ArgumentNullException(nameof(grid));
        if (inputShape is null) throw new ArgumentNullException(nameof(inputShape));
        // Every mode and padding, Bilinear + Zeros included: the exact derivative of the mode-aware forward,
        // with PyTorch's choice at the points where it is one-sided (a coordinate exactly on pixel -1).
        return GridSampleTapBackward(gradOutput, null, grid, inputShape, mode, padding, alignCorners, wantGrid: false);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> GridSampleBackwardGrid<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners)
    {
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (grid is null) throw new ArgumentNullException(nameof(grid));
        return GridSampleTapBackward(gradOutput, input, grid, input._shape, mode, padding, alignCorners, wantGrid: true);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> AffineGrid3D<T>(Tensor<T> theta, int outputDepth, int outputHeight, int outputWidth, bool alignCorners = false)
    {
        if (theta is null) throw new ArgumentNullException(nameof(theta));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { theta },
                engine => engine.AffineGrid3D(
                    theta, outputDepth, outputHeight, outputWidth, alignCorners));
        if (theta.Rank != 3 || theta._shape[1] != 3 || theta._shape[2] != 4)
            throw new ArgumentException("theta must be [N, 3, 4].");

        // Compiled training: the theta -> grid edge as a lazy node (see AffineGrid).
        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
        {
            var capturedTheta = theta;
            return scope.RecordUnary(LazyNodeType.Custom, "AffineGrid3D", theta,
                new[] { theta._shape[0], outputDepth, outputHeight, outputWidth, 3 },
                (eng, output) =>
                {
                    var replayed = eng.AffineGrid3D(capturedTheta, outputDepth, outputHeight, outputWidth, alignCorners);
                    DirectGpuTensorEngine.CopyResultInto(eng, replayed, output);
                },
                AiDotNet.Tensors.Engines.Autodiff.BackwardFunctions<T>.AffineGrid3DBackward,
                new object[] { outputDepth, outputHeight, outputWidth, alignCorners });
        }

        var result = AffineGrid3DImpl(theta, outputDepth, outputHeight, outputWidth, alignCorners);
        AiDotNet.Tensors.Engines.Autodiff.DifferentiableOps.RecordUnary(
            "AffineGrid3D", result, theta,
            AiDotNet.Tensors.Engines.Autodiff.BackwardFunctions<T>.AffineGrid3DBackward,
            new object[] { outputDepth, outputHeight, outputWidth, alignCorners });
        return result;
    }

    private Tensor<T> AffineGrid3DImpl<T>(Tensor<T> theta, int outputDepth, int outputHeight, int outputWidth, bool alignCorners)
    {
        if (theta.Rank != 3 || theta._shape[1] != 3 || theta._shape[2] != 4)
            throw new ArgumentException("theta must be [N, 3, 4].");
        int N = theta._shape[0];
        var grid = new Tensor<T>(new[] { N, outputDepth, outputHeight, outputWidth, 3 });
        if (grid.Length == 0) return grid;

        var ops = MathHelper.GetNumericOperations<T>();
        using var tLease = theta.Lease();
        var t = tLease.Span;
        using var gLease = grid.LeaseWritable();
        var g = gLease.Span;

        for (int n = 0; n < N; n++)
        {
            int tBase = n * 12; // 3 × 4 affine matrix
            for (int d = 0; d < outputDepth; d++)
            {
                double z = GridCoordinate(d, outputDepth, alignCorners);
                for (int h = 0; h < outputHeight; h++)
                {
                    double y = GridCoordinate(h, outputHeight, alignCorners);
                    for (int w = 0; w < outputWidth; w++)
                    {
                        double x = GridCoordinate(w, outputWidth, alignCorners);
                        int gBase = (((n * outputDepth + d) * outputHeight + h) * outputWidth + w) * 3;
                        for (int row = 0; row < 3; row++)
                        {
                            double v =
                                ops.ToDouble(t[tBase + row * 4]) * x +
                                ops.ToDouble(t[tBase + row * 4 + 1]) * y +
                                ops.ToDouble(t[tBase + row * 4 + 2]) * z +
                                ops.ToDouble(t[tBase + row * 4 + 3]);
                            g[gBase + row] = ops.FromDouble(v);
                        }
                    }
                }
            }
        }
        return grid;
    }

    private static double GridCoordinate(int idx, int size, bool alignCorners)
    {
        if (size <= 1) return 0.0;
        return alignCorners
            ? -1.0 + 2.0 * idx / (size - 1)
            : -1.0 + (2.0 * idx + 1.0) / size;
    }

    private static void InterpolateBicubic2DFloat<T>(Tensor<T> input, Tensor<T> output, bool alignCorners)
    {
        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        int outH = output._shape[2], outW = output._shape[3];
        using var srcLease = input.Lease();
        using var dstLease = output.LeaseWritable();
        ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcLease.Span));
        ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstLease.Span));

        // Precompute x-axis weights and clamped indices once (shared across all N * C * outH rows!)
        int[] xIdx = ArrayPool<int>.Shared.Rent(outW * 4);
        double[] xW = ArrayPool<double>.Shared.Rent(outW * 4);
        try
        {
            Span<double> tmpW = stackalloc double[4];
            for (int x = 0; x < outW; x++)
            {
                double sx = SourceCoordinate(x, outW, W, alignCorners);
                int x0 = (int)Math.Floor(sx);
                CubicWeightsInto(sx - x0, tmpW);
                int o = x * 4;
                for (int xx = 0; xx < 4; xx++)
                {
                    xIdx[o + xx] = ClampInt(x0 - 1 + xx, 0, W - 1);
                    xW[o + xx] = tmpW[xx];
                }
            }

            Span<double> wy = stackalloc double[4];
            Span<int> yIdx = stackalloc int[4];
            for (int n = 0; n < N; n++)
            for (int c = 0; c < C; c++)
            {
                int srcBase = (n * C + c) * H * W;
                int dstBase = (n * C + c) * outH * outW;
                for (int y = 0; y < outH; y++)
                {
                    double sy = SourceCoordinate(y, outH, H, alignCorners);
                    int y0 = (int)Math.Floor(sy);
                    CubicWeightsInto(sy - y0, wy);
                    for (int yy = 0; yy < 4; yy++) yIdx[yy] = srcBase + ClampInt(y0 - 1 + yy, 0, H - 1) * W;
                    int r0 = yIdx[0], r1 = yIdx[1], r2 = yIdx[2], r3 = yIdx[3];
                    double wy0 = wy[0], wy1 = wy[1], wy2 = wy[2], wy3 = wy[3];
                    int dstRow = dstBase + y * outW;
                    for (int x = 0; x < outW; x++)
                    {
                        int xo = x * 4;
                        int xi0 = xIdx[xo], xi1 = xIdx[xo + 1], xi2 = xIdx[xo + 2], xi3 = xIdx[xo + 3];
                        double wx0 = xW[xo], wx1 = xW[xo + 1], wx2 = xW[xo + 2], wx3 = xW[xo + 3];
                        double acc =
                            wy0 * (wx0 * Unsafe.Add(ref srcRef, r0 + xi0) + wx1 * Unsafe.Add(ref srcRef, r0 + xi1) + wx2 * Unsafe.Add(ref srcRef, r0 + xi2) + wx3 * Unsafe.Add(ref srcRef, r0 + xi3)) +
                            wy1 * (wx0 * Unsafe.Add(ref srcRef, r1 + xi0) + wx1 * Unsafe.Add(ref srcRef, r1 + xi1) + wx2 * Unsafe.Add(ref srcRef, r1 + xi2) + wx3 * Unsafe.Add(ref srcRef, r1 + xi3)) +
                            wy2 * (wx0 * Unsafe.Add(ref srcRef, r2 + xi0) + wx1 * Unsafe.Add(ref srcRef, r2 + xi1) + wx2 * Unsafe.Add(ref srcRef, r2 + xi2) + wx3 * Unsafe.Add(ref srcRef, r2 + xi3)) +
                            wy3 * (wx0 * Unsafe.Add(ref srcRef, r3 + xi0) + wx1 * Unsafe.Add(ref srcRef, r3 + xi1) + wx2 * Unsafe.Add(ref srcRef, r3 + xi2) + wx3 * Unsafe.Add(ref srcRef, r3 + xi3));
                        Unsafe.Add(ref dstRef, dstRow + x) = (float)acc;
                    }
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(xIdx);
            ArrayPool<double>.Shared.Return(xW);
        }
    }

    private static void InterpolateBicubic2DDouble<T>(Tensor<T> input, Tensor<T> output, bool alignCorners)
    {
        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        int outH = output._shape[2], outW = output._shape[3];
        using var srcLease = input.Lease();
        using var dstLease = output.LeaseWritable();
        ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcLease.Span));
        ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstLease.Span));

        int[] xIdx = ArrayPool<int>.Shared.Rent(outW * 4);
        double[] xW = ArrayPool<double>.Shared.Rent(outW * 4);
        try
        {
            Span<double> tmpW = stackalloc double[4];
            for (int x = 0; x < outW; x++)
            {
                double sx = SourceCoordinate(x, outW, W, alignCorners);
                int x0 = (int)Math.Floor(sx);
                CubicWeightsInto(sx - x0, tmpW);
                int o = x * 4;
                for (int xx = 0; xx < 4; xx++)
                {
                    xIdx[o + xx] = ClampInt(x0 - 1 + xx, 0, W - 1);
                    xW[o + xx] = tmpW[xx];
                }
            }

            Span<double> wy = stackalloc double[4];
            Span<int> yIdx = stackalloc int[4];
            for (int n = 0; n < N; n++)
            for (int c = 0; c < C; c++)
            {
                int srcBase = (n * C + c) * H * W;
                int dstBase = (n * C + c) * outH * outW;
                for (int y = 0; y < outH; y++)
                {
                    double sy = SourceCoordinate(y, outH, H, alignCorners);
                    int y0 = (int)Math.Floor(sy);
                    CubicWeightsInto(sy - y0, wy);
                    for (int yy = 0; yy < 4; yy++) yIdx[yy] = srcBase + ClampInt(y0 - 1 + yy, 0, H - 1) * W;
                    int r0 = yIdx[0], r1 = yIdx[1], r2 = yIdx[2], r3 = yIdx[3];
                    double wy0 = wy[0], wy1 = wy[1], wy2 = wy[2], wy3 = wy[3];
                    int dstRow = dstBase + y * outW;
                    for (int x = 0; x < outW; x++)
                    {
                        int xo = x * 4;
                        int xi0 = xIdx[xo], xi1 = xIdx[xo + 1], xi2 = xIdx[xo + 2], xi3 = xIdx[xo + 3];
                        double wx0 = xW[xo], wx1 = xW[xo + 1], wx2 = xW[xo + 2], wx3 = xW[xo + 3];
                        double acc =
                            wy0 * (wx0 * Unsafe.Add(ref srcRef, r0 + xi0) + wx1 * Unsafe.Add(ref srcRef, r0 + xi1) + wx2 * Unsafe.Add(ref srcRef, r0 + xi2) + wx3 * Unsafe.Add(ref srcRef, r0 + xi3)) +
                            wy1 * (wx0 * Unsafe.Add(ref srcRef, r1 + xi0) + wx1 * Unsafe.Add(ref srcRef, r1 + xi1) + wx2 * Unsafe.Add(ref srcRef, r1 + xi2) + wx3 * Unsafe.Add(ref srcRef, r1 + xi3)) +
                            wy2 * (wx0 * Unsafe.Add(ref srcRef, r2 + xi0) + wx1 * Unsafe.Add(ref srcRef, r2 + xi1) + wx2 * Unsafe.Add(ref srcRef, r2 + xi2) + wx3 * Unsafe.Add(ref srcRef, r2 + xi3)) +
                            wy3 * (wx0 * Unsafe.Add(ref srcRef, r3 + xi0) + wx1 * Unsafe.Add(ref srcRef, r3 + xi1) + wx2 * Unsafe.Add(ref srcRef, r3 + xi2) + wx3 * Unsafe.Add(ref srcRef, r3 + xi3));
                        Unsafe.Add(ref dstRef, dstRow + x) = acc;
                    }
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(xIdx);
            ArrayPool<double>.Shared.Return(xW);
        }
    }

    private static void GridSampleFloat<T>(Tensor<T> input, Tensor<T> grid, Tensor<T> output,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners)
    {
        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        int outH = grid._shape[1], outW = grid._shape[2];
        using var srcLease = input.Lease();
        using var gLease = grid.Lease();
        using var dstLease = output.LeaseWritable();
        ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcLease.Span));
        ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gLease.Span));
        ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstLease.Span));

        Span<int> tx = stackalloc int[4];
        Span<int> ty = stackalloc int[4];
        Span<double> wx = stackalloc double[4];
        Span<double> wy = stackalloc double[4];
        Span<double> dwx = stackalloc double[4];
        Span<double> dwy = stackalloc double[4];

        int outHW = outH * outW;
        for (int point = 0; point < N * outHW; point++)
        {
            int n = point / outHW, rem = point - n * outHW, oy = rem / outW, ox = rem - oy * outW;
            int gOff = point * 2;
            double sx = NormalizedToPixel(Unsafe.Add(ref gRef, gOff), W, alignCorners);
            double sy = NormalizedToPixel(Unsafe.Add(ref gRef, gOff + 1), H, alignCorners);
            if (!GridPointSamples(sx) || !GridPointSamples(sy))
            {
                for (int c = 0; c < C; c++) Unsafe.Add(ref dstRef, ((n * C + c) * outH + oy) * outW + ox) = 0f;
                continue;
            }
            int taps = GridAxisTaps(sx, W, mode, padding, alignCorners, tx, wx, dwx);
            GridAxisTaps(sy, H, mode, padding, alignCorners, ty, wy, dwy);
            for (int c = 0; c < C; c++)
            {
                int plane = (n * C + c) * H;
                double acc = 0.0;
                for (int j = 0; j < taps; j++)
                {
                    if (ty[j] < 0) continue;
                    int row = (plane + ty[j]) * W;
                    double rowAcc = 0.0;
                    for (int i = 0; i < taps; i++)
                        if (tx[i] >= 0) rowAcc += wx[i] * Unsafe.Add(ref srcRef, row + tx[i]);
                    acc += wy[j] * rowAcc;
                }
                Unsafe.Add(ref dstRef, ((n * C + c) * outH + oy) * outW + ox) = (float)acc;
            }
        }
    }

    private static void GridSampleDouble<T>(Tensor<T> input, Tensor<T> grid, Tensor<T> output,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners)
    {
        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        int outH = grid._shape[1], outW = grid._shape[2];
        using var srcLease = input.Lease();
        using var gLease = grid.Lease();
        using var dstLease = output.LeaseWritable();
        ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcLease.Span));
        ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gLease.Span));
        ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstLease.Span));

        Span<int> tx = stackalloc int[4];
        Span<int> ty = stackalloc int[4];
        Span<double> wx = stackalloc double[4];
        Span<double> wy = stackalloc double[4];
        Span<double> dwx = stackalloc double[4];
        Span<double> dwy = stackalloc double[4];

        int outHW = outH * outW;
        for (int point = 0; point < N * outHW; point++)
        {
            int n = point / outHW, rem = point - n * outHW, oy = rem / outW, ox = rem - oy * outW;
            int gOff = point * 2;
            double sx = NormalizedToPixel(Unsafe.Add(ref gRef, gOff), W, alignCorners);
            double sy = NormalizedToPixel(Unsafe.Add(ref gRef, gOff + 1), H, alignCorners);
            if (!GridPointSamples(sx) || !GridPointSamples(sy))
            {
                for (int c = 0; c < C; c++) Unsafe.Add(ref dstRef, ((n * C + c) * outH + oy) * outW + ox) = 0.0;
                continue;
            }
            int taps = GridAxisTaps(sx, W, mode, padding, alignCorners, tx, wx, dwx);
            GridAxisTaps(sy, H, mode, padding, alignCorners, ty, wy, dwy);
            for (int c = 0; c < C; c++)
            {
                int plane = (n * C + c) * H;
                double acc = 0.0;
                for (int j = 0; j < taps; j++)
                {
                    if (ty[j] < 0) continue;
                    int row = (plane + ty[j]) * W;
                    double rowAcc = 0.0;
                    for (int i = 0; i < taps; i++)
                        if (tx[i] >= 0) rowAcc += wx[i] * Unsafe.Add(ref srcRef, row + tx[i]);
                    acc += wy[j] * rowAcc;
                }
                Unsafe.Add(ref dstRef, ((n * C + c) * outH + oy) * outW + ox) = acc;
            }
        }
    }

    private static Tensor<T> GridSampleTapBackwardFloat<T>(Tensor<T> gradOutput, Tensor<T>? input, Tensor<T> grid,
        Tensor<T> result, int[] inputShape, GridSampleMode mode, GridSamplePadding padding, bool alignCorners, bool wantGrid)
    {
        int N = inputShape[0], C = inputShape[1], H = inputShape[2], W = inputShape[3];
        int outH = grid._shape[1], outW = grid._shape[2];
        int resLen = result.Length;

        using var goLease = gradOutput.Lease();
        using var gLease = grid.Lease();
        Tensor<T> srcTensor = wantGrid
            ? input ?? throw new ArgumentNullException(nameof(input), "The grid gradient needs the forward input.")
            : gradOutput;
        using var inLease = srcTensor.Lease();

        ref float goRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(goLease.Span));
        ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gLease.Span));
        ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inLease.Span));

        double[] acc = ArrayPool<double>.Shared.Rent(resLen);
        try
        {
            Array.Clear(acc, 0, resLen);
            double dsxdgx = alignCorners ? (W - 1) * 0.5 : W * 0.5;
            double dsydgy = alignCorners ? (H - 1) * 0.5 : H * 0.5;
            Span<double> wx = stackalloc double[4];
            Span<double> wy = stackalloc double[4];
            Span<double> dwx = stackalloc double[4];
            Span<double> dwy = stackalloc double[4];
            Span<int> tx = stackalloc int[4];
            Span<int> ty = stackalloc int[4];

            int outHW = outH * outW;
            for (int point = 0; point < N * outHW; point++)
            {
                int n = point / outHW, rem = point - n * outHW, oy = rem / outW, ox = rem - oy * outW;
                int gOff = point * 2;
                double sx = NormalizedToPixel(Unsafe.Add(ref gRef, gOff), W, alignCorners);
                double sy = NormalizedToPixel(Unsafe.Add(ref gRef, gOff + 1), H, alignCorners);
                if (!GridPointSamples(sx) || !GridPointSamples(sy)) continue;

                int taps = GridAxisTaps(sx, W, mode, padding, alignCorners, tx, wx, dwx);
                GridAxisTaps(sy, H, mode, padding, alignCorners, ty, wy, dwy);

                double gradX = 0.0, gradY = 0.0;
                for (int c = 0; c < C; c++)
                {
                    double gc = Unsafe.Add(ref goRef, ((n * C + c) * outH + oy) * outW + ox);
                    int plane = (n * C + c) * H;
                    for (int j = 0; j < taps; j++)
                    {
                        if (ty[j] < 0) continue;
                        int row = (plane + ty[j]) * W;
                        for (int i = 0; i < taps; i++)
                        {
                            if (tx[i] < 0) continue;
                            if (wantGrid)
                            {
                                double v = gc * Unsafe.Add(ref srcRef, row + tx[i]);
                                gradX += v * dwx[i] * wy[j];
                                gradY += v * wx[i] * dwy[j];
                            }
                            else
                            {
                                acc[row + tx[i]] += gc * wx[i] * wy[j];
                            }
                        }
                    }
                }
                if (wantGrid)
                {
                    acc[gOff] = gradX * dsxdgx;
                    acc[gOff + 1] = gradY * dsydgy;
                }
            }

            using var outLease = result.LeaseWritable();
            ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outLease.Span));
            for (int i = 0; i < resLen; i++) Unsafe.Add(ref dstRef, i) = (float)acc[i];
            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(acc);
        }
    }

    private static Tensor<T> GridSampleTapBackwardDouble<T>(Tensor<T> gradOutput, Tensor<T>? input, Tensor<T> grid,
        Tensor<T> result, int[] inputShape, GridSampleMode mode, GridSamplePadding padding, bool alignCorners, bool wantGrid)
    {
        int N = inputShape[0], C = inputShape[1], H = inputShape[2], W = inputShape[3];
        int outH = grid._shape[1], outW = grid._shape[2];
        int resLen = result.Length;

        using var goLease = gradOutput.Lease();
        using var gLease = grid.Lease();
        Tensor<T> srcTensor = wantGrid
            ? input ?? throw new ArgumentNullException(nameof(input), "The grid gradient needs the forward input.")
            : gradOutput;
        using var inLease = srcTensor.Lease();

        ref double goRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(goLease.Span));
        ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gLease.Span));
        ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inLease.Span));

        using var outLease = result.LeaseWritable();
        ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outLease.Span));

        double dsxdgx = alignCorners ? (W - 1) * 0.5 : W * 0.5;
        double dsydgy = alignCorners ? (H - 1) * 0.5 : H * 0.5;
        Span<double> wx = stackalloc double[4];
        Span<double> wy = stackalloc double[4];
        Span<double> dwx = stackalloc double[4];
        Span<double> dwy = stackalloc double[4];
        Span<int> tx = stackalloc int[4];
        Span<int> ty = stackalloc int[4];

        int outHW = outH * outW;
        for (int point = 0; point < N * outHW; point++)
        {
            int n = point / outHW, rem = point - n * outHW, oy = rem / outW, ox = rem - oy * outW;
            int gOff = point * 2;
            double sx = NormalizedToPixel(Unsafe.Add(ref gRef, gOff), W, alignCorners);
            double sy = NormalizedToPixel(Unsafe.Add(ref gRef, gOff + 1), H, alignCorners);
            if (!GridPointSamples(sx) || !GridPointSamples(sy)) continue;

            int taps = GridAxisTaps(sx, W, mode, padding, alignCorners, tx, wx, dwx);
            GridAxisTaps(sy, H, mode, padding, alignCorners, ty, wy, dwy);

            double gradX = 0.0, gradY = 0.0;
            for (int c = 0; c < C; c++)
            {
                double gc = Unsafe.Add(ref goRef, ((n * C + c) * outH + oy) * outW + ox);
                int plane = (n * C + c) * H;
                for (int j = 0; j < taps; j++)
                {
                    if (ty[j] < 0) continue;
                    int row = (plane + ty[j]) * W;
                    for (int i = 0; i < taps; i++)
                    {
                        if (tx[i] < 0) continue;
                        if (wantGrid)
                        {
                            double v = gc * Unsafe.Add(ref srcRef, row + tx[i]);
                            gradX += v * dwx[i] * wy[j];
                            gradY += v * wx[i] * dwy[j];
                        }
                        else
                        {
                            Unsafe.Add(ref dstRef, row + tx[i]) += gc * wx[i] * wy[j];
                        }
                    }
                }
            }
            if (wantGrid)
            {
                Unsafe.Add(ref dstRef, gOff) = gradX * dsxdgx;
                Unsafe.Add(ref dstRef, gOff + 1) = gradY * dsydgy;
            }
        }
        return result;
    }
}
