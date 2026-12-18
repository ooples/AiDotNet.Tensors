// Copyright (c) CrowdTrainer LLC. All rights reserved.
// GPU dispatch for the geometry / sampling ops added by Issue #217:
// Interpolate, PadNd, GridSample (extended), AffineGrid3D. Falls through
// to CpuEngine via inherited base.* when the backend does not implement
// IGeometryBackend, T != float, or the shape / mode combination isn't on
// the GPU's supported surface (1D/3D Interpolate, rank ≠ 4 PadNd, etc.).

using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <inheritdoc/>
    public override Tensor<T> Interpolate<T>(Tensor<T> input, int[] sizes, InterpolateMode mode, bool alignCorners = false)
    {
        // Capture the differentiable node before native dispatch. During compiled replay GraphMode
        // is inactive, so the same node still executes the backend's resident interpolation kernel.
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.Interpolate(input, sizes, mode, alignCorners);

        // GPU surface: T=float, 4D NCHW, modes Nearest/Bilinear/Bicubic/Area.
        if (typeof(T) == typeof(float)
            && input.Rank == 4
            && sizes.Length == 2
            && IsGpuInterpolateMode(mode))
        {
            try
            {
                using var __gpuOp = EnterGpuOp();
                if (TryGetBackend(out var backend) && backend is IGeometryBackend geom)
                {
                    int N = input._shape[0], C = input._shape[1];
                    int Hin = input._shape[2], Win = input._shape[3];
                    int Hout = sizes[0], Wout = sizes[1];
                    int outLen = N * C * Hout * Wout;
                    if (outLen == 0)
                        return new Tensor<T>(new[] { N, C, Hout, Wout });
                    OwnedBuffer inBuf = default, outBuf = default;
                    try
                    {
                        inBuf = GetOrAllocateBuffer(backend, input);
                        outBuf = AllocateFullyWrittenOutputBuffer(backend, outLen);
                        geom.Interpolate2D(inBuf.Buffer, outBuf.Buffer,
                            N, C, Hin, Win, Hout, Wout, (int)mode, alignCorners);
                        var result = DeferTensorResult<T>(backend, outBuf.Buffer, outLen, new[] { N, C, Hout, Wout });
                        outBuf.RelinquishOwnership();
                        return result;
                    }
                    finally
                    {
                        outBuf.DisposeAfterQueuedUse(backend);
                        inBuf.DisposeAfterQueuedUse(backend);
                    }
                }
            }
            catch (NotSupportedException capabilityGap)
            {
                GpuLaunchProbe.OnFallback("Interpolate", capabilityGap);
                if (ThrowOnGpuKernelFallback) throw;
            }
        }
        return base.Interpolate(input, sizes, mode, alignCorners);
    }

    /// <inheritdoc/>
    public override Tensor<T> InterpolateByScale<T>(Tensor<T> input, double[] scaleFactors, InterpolateMode mode, bool alignCorners = false)
        => base.InterpolateByScale(input, scaleFactors, mode, alignCorners);

    /// <inheritdoc/>
    public override Tensor<T> PadNd<T>(Tensor<T> input, int[] pad, PadMode mode, T value = default!)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (pad is null) throw new ArgumentNullException(nameof(pad));
        if ((pad.Length & 1) != 0)
            throw new ArgumentException("pad length must be even (before/after pairs).", nameof(pad));
        int padAxes = pad.Length / 2;
        if (padAxes > input.Rank)
            throw new ArgumentException($"pad covers {padAxes} axes but input has only {input.Rank}.", nameof(pad));

        if (typeof(T) != typeof(float) || !input.IsContiguous
            || Compilation.GraphMode.IsActive || !TryGetBackend(out var backend))
            return base.PadNd(input, pad, mode, value);

        var result = PadNdOnDevice(backend, input, pad, mode, value, padAxes);
        // Same node and saved state CpuEngine records; an empty output has nothing to differentiate.
        if (result.Length > 0)
            Autodiff.DifferentiableOps.RecordUnary("PadNd", result, input,
                Autodiff.BackwardFunctions<T>.PadNdBackward, new object[] { (int[])pad.Clone(), mode });
        return result;
    }

    private Tensor<T> PadNdOnDevice<T>(IDirectGpuBackend backend, Tensor<T> input, int[] pad, PadMode mode, T value,
        int padAxes)
    {

        var before = new int[input.Rank];
        var after = new int[input.Rank];
        for (int i = 0; i < padAxes; i++)
        {
            int axis = input.Rank - 1 - i;
            before[axis] = pad[i * 2];
            after[axis] = pad[i * 2 + 1];
            if (before[axis] < 0 || after[axis] < 0)
                throw new ArgumentException("pad amounts must be non-negative.", nameof(pad));
        }

        var outputShape = new int[input.Rank];
        int outputLength = 1;
        for (int axis = 0; axis < input.Rank; axis++)
        {
            outputShape[axis] = checked(input._shape[axis] + before[axis] + after[axis]);
            outputLength = checked(outputLength * outputShape[axis]);
        }
        if (outputLength == 0)
            return new Tensor<T>(outputShape);

        float padValue = (float)(object)value!;
        using var inputBuffer = GetOrAllocateBuffer(backend, input);

        if (input.Rank >= 1 && input.Rank <= 4 && backend is IGeometryBackend geometry)
        {
            var dimensions = new[] { 1, 1, 1, 1 };
            var padBefore = new int[4];
            var padAfter = new int[4];
            int axisOffset = 4 - input.Rank;
            for (int axis = 0; axis < input.Rank; axis++)
            {
                dimensions[axisOffset + axis] = input._shape[axis];
                padBefore[axisOffset + axis] = before[axis];
                padAfter[axisOffset + axis] = after[axis];
            }

            return DispatchDeferredGpuOp<T>(backend, outputLength, outputShape, output =>
                geometry.Pad4D(inputBuffer.Buffer, output,
                    dimensions[0], dimensions[1], dimensions[2], dimensions[3],
                    padBefore[0], padAfter[0], padBefore[1], padAfter[1],
                    padBefore[2], padAfter[2], padBefore[3], padAfter[3],
                    (int)mode, padValue));
        }

        var sourceStrides = new int[input.Rank];
        var outputStrides = new int[input.Rank];
        sourceStrides[input.Rank - 1] = 1;
        outputStrides[input.Rank - 1] = 1;
        for (int axis = input.Rank - 2; axis >= 0; axis--)
        {
            sourceStrides[axis] = checked(sourceStrides[axis + 1] * input._shape[axis + 1]);
            outputStrides[axis] = checked(outputStrides[axis + 1] * outputShape[axis + 1]);
        }

        return DispatchDeferredGpuOp<T>(backend, outputLength, outputShape, output =>
        {
            if (mode == PadMode.Constant)
                backend.Fill(output, padValue, outputLength);

            for (int outputOffset = 0; outputOffset < outputLength; outputOffset++)
            {
                int remainder = outputOffset;
                int sourceOffset = 0;
                bool inBounds = true;
                for (int axis = 0; axis < input.Rank; axis++)
                {
                    int outputIndex = remainder / outputStrides[axis];
                    remainder %= outputStrides[axis];
                    int sourceIndex = outputIndex - before[axis];
                    int extent = input._shape[axis];
                    if (sourceIndex < 0 || sourceIndex >= extent)
                    {
                        if (mode == PadMode.Constant)
                        {
                            inBounds = false;
                            break;
                        }
                        sourceIndex = MapPadBoundary(sourceIndex, extent, mode);
                    }
                    sourceOffset += sourceIndex * sourceStrides[axis];
                }
                if (inBounds)
                    backend.Copy(inputBuffer.Buffer, sourceOffset, output, outputOffset, 1);
            }
        });
    }

    private static int MapPadBoundary(int index, int extent, PadMode mode)
    {
        if (extent <= 0) return 0;
        if (mode == PadMode.Replicate)
            return index < 0 ? 0 : (index >= extent ? extent - 1 : index);
        if (mode == PadMode.Reflect)
        {
            if (extent == 1) return 0;
            int period = 2 * (extent - 1);
            int reflected = ((index % period) + period) % period;
            return reflected < extent ? reflected : period - reflected;
        }
        if (mode == PadMode.Circular)
            return ((index % extent) + extent) % extent;
        return 0;
    }

    /// <inheritdoc/>
    public override Tensor<T> GridSample<T>(Tensor<T> input, Tensor<T> grid,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners)
    {
        // Under GraphMode the base records the lazy node; its compiled replay runs outside GraphMode and lands here.
        if (typeof(T) == typeof(float) && !Compilation.GraphMode.IsActive
            && input.Rank == 4 && grid.Rank == 4 && grid._shape[3] == 2)
        {
            try
            {
                using var __gpuOp = EnterGpuOp();
                if (TryGetBackend(out var backend) && backend is IGeometryBackend geom)
                {
                    int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
                    int outH = grid._shape[1], outW = grid._shape[2];
                    int outLen = N * outH * outW * C;
                    if (outLen == 0) return new Tensor<T>(new[] { N, C, outH, outW });
                    OwnedBuffer inBuf = default, grBuf = default, outBuf = default;
                    try
                    {
                        inBuf = GetOrAllocateBuffer(backend, input);
                        grBuf = GetOrAllocateBuffer(backend, grid);
                        outBuf = AllocateFullyWrittenOutputBuffer(backend, outLen);
                        geom.GridSample2D(inBuf.Buffer, grBuf.Buffer, outBuf.Buffer,
                            N, H, W, C, outH, outW, (int)mode, (int)padding, alignCorners);
                        var sampled = DeferTensorResult<T>(backend, outBuf.Buffer, outLen, new[] { N, C, outH, outW });
                        outBuf.RelinquishOwnership();
                        // The device result needs the same input/grid edges the CPU path records, or a tape
                        // around a GPU GridSample (a spatial transformer, a flow warp) got no gradient.
                        Autodiff.DifferentiableOps.RecordBinary("GridSample", sampled, input, grid,
                            Autodiff.BackwardFunctions<T>.GridSampleModeBackward,
                            new object[] { (int)mode, (int)padding, alignCorners });
                        return sampled;
                    }
                    finally
                    {
                        outBuf.DisposeAfterQueuedUse(backend);
                        grBuf.DisposeAfterQueuedUse(backend);
                        inBuf.DisposeAfterQueuedUse(backend);
                    }
                }
            }
            catch (NotSupportedException capabilityGap)
            {
                GpuLaunchProbe.OnFallback("GridSample", capabilityGap);
                if (ThrowOnGpuKernelFallback) throw;
            }
        }
        return base.GridSample(input, grid, mode, padding, alignCorners);
    }

    /// <inheritdoc/>
    public override Tensor<T> AffineGrid3D<T>(Tensor<T> theta, int outputDepth, int outputHeight, int outputWidth, bool alignCorners = false)
    {
        if (typeof(T) == typeof(float) && !Compilation.GraphMode.IsActive
            && theta.Rank == 3 && theta._shape[1] == 3 && theta._shape[2] == 4)
        {
            try
            {
                using var __gpuOp = EnterGpuOp();
                if (TryGetBackend(out var backend) && backend is IGeometryBackend geom)
                {
                    int N = theta._shape[0];
                    int outLen = N * outputDepth * outputHeight * outputWidth * 3;
                    if (outLen == 0) return new Tensor<T>(new[] { N, outputDepth, outputHeight, outputWidth, 3 });
                    OwnedBuffer tBuf = default, gBuf = default;
                    try
                    {
                        tBuf = GetOrAllocateBuffer(backend, theta);
                        gBuf = AllocateFullyWrittenOutputBuffer(backend, outLen);
                        geom.AffineGrid3D(tBuf.Buffer, gBuf.Buffer,
                            N, outputDepth, outputHeight, outputWidth, alignCorners);
                        var grid = DeferTensorResult<T>(backend, gBuf.Buffer, outLen, new[] { N, outputDepth, outputHeight, outputWidth, 3 });
                        gBuf.RelinquishOwnership();
                        Autodiff.DifferentiableOps.RecordUnary("AffineGrid3D", grid, theta,
                            Autodiff.BackwardFunctions<T>.AffineGrid3DBackward,
                            new object[] { outputDepth, outputHeight, outputWidth, alignCorners });
                        return grid;
                    }
                    finally
                    {
                        gBuf.DisposeAfterQueuedUse(backend);
                        tBuf.DisposeAfterQueuedUse(backend);
                    }
                }
            }
            catch (NotSupportedException capabilityGap)
            {
                GpuLaunchProbe.OnFallback("AffineGrid3D", capabilityGap);
                if (ThrowOnGpuKernelFallback) throw;
            }
        }
        return base.AffineGrid3D(theta, outputDepth, outputHeight, outputWidth, alignCorners);
    }

    /// <summary>
    /// GPU Interpolate2D kernel supports nearest, bilinear, bicubic and
    /// area. Linear (1D) and trilinear (3D) fall through to CPU because
    /// they need 3D / 5D tensor handling respectively.
    /// </summary>
    private static bool IsGpuInterpolateMode(InterpolateMode mode)
        => mode == InterpolateMode.Nearest
           || mode == InterpolateMode.Bilinear
           || mode == InterpolateMode.Bicubic
           || mode == InterpolateMode.Area;
}
