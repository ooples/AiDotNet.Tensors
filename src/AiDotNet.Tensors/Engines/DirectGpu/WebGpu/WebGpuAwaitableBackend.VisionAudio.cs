// Copyright (c) CrowdTrainer LLC. All rights reserved.

#if NET7_0_OR_GREATER
using System.Threading.Tasks;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

// Geometry, detection, RoI and audio kernels (#1811): each forwards to the core's task-returning kernel.
public sealed partial class WebGpuAwaitableBackend
{
    /// <inheritdoc/>
    public IGpuBuffer AllocateIntBuffer(int[] data) => _core.AllocateIntBuffer(data);

    /// <inheritdoc/>
    public Task Interpolate2DAsync(IGpuBuffer input, IGpuBuffer output, int N, int C, int Hin, int Win, int Hout, int Wout,
        int mode, bool alignCorners)
        => _core.Interpolate2DAsync(input, output, N, C, Hin, Win, Hout, Wout, mode, alignCorners);

    /// <inheritdoc/>
    public Task GridSample2DAsync(IGpuBuffer input, IGpuBuffer grid, IGpuBuffer output, int N, int H, int W, int C,
        int outH, int outW, int mode, int padding, bool alignCorners)
        => _core.GridSample2DAsync(input, grid, output, N, H, W, C, outH, outW, mode, padding, alignCorners);

    /// <inheritdoc/>
    public Task GridSample2DBackwardInputAsync(IGpuBuffer gradOutput, IGpuBuffer grid, IGpuBuffer gradInput, int N, int H, int W,
        int C, int outH, int outW, int mode, int padding, bool alignCorners)
        => _core.GridSample2DBackwardInputAsync(gradOutput, grid, gradInput, N, H, W, C, outH, outW, mode, padding, alignCorners);

    /// <inheritdoc/>
    public Task GridSample2DBackwardGridAsync(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer grid, IGpuBuffer gradGrid,
        int N, int H, int W, int C, int outH, int outW, int mode, int padding, bool alignCorners)
        => _core.GridSample2DBackwardGridAsync(gradOutput, input, grid, gradGrid, N, H, W, C, outH, outW, mode, padding, alignCorners);

    /// <inheritdoc/>
    public Task AffineGrid3DAsync(IGpuBuffer theta, IGpuBuffer grid, int N, int D, int H, int W, bool alignCorners)
        => _core.AffineGrid3DAsync(theta, grid, N, D, H, W, alignCorners);

    /// <inheritdoc/>
    public Task BoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m)
        => _core.BoxIouAsync(boxesA, boxesB, output, n, m);

    /// <inheritdoc/>
    public Task GeneralizedBoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m)
        => _core.GeneralizedBoxIouAsync(boxesA, boxesB, output, n, m);

    /// <inheritdoc/>
    public Task DistanceBoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m)
        => _core.DistanceBoxIouAsync(boxesA, boxesB, output, n, m);

    /// <inheritdoc/>
    public Task CompleteBoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m)
        => _core.CompleteBoxIouAsync(boxesA, boxesB, output, n, m);

    /// <inheritdoc/>
    public Task BoxAreaAsync(IGpuBuffer boxes, IGpuBuffer output, int n) => _core.BoxAreaAsync(boxes, output, n);

    /// <inheritdoc/>
    public Task BoxConvertAsync(IGpuBuffer boxes, IGpuBuffer output, int n, int fromFormat, int toFormat)
        => _core.BoxConvertAsync(boxes, output, n, fromFormat, toFormat);

    /// <inheritdoc/>
    public Task IouFamilyBackwardAsync(IGpuBuffer gradOutput, IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer gradA,
        IGpuBuffer gradB, int n, int m, int variant)
        => _core.IouFamilyBackwardAsync(gradOutput, boxesA, boxesB, gradA, gradB, n, m, variant);

    /// <inheritdoc/>
    public Task RoIAlignAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K,
        int outH, int outW, float spatialScale, int samplingRatio, bool aligned)
        => _core.RoIAlignAsync(input, boxes, output, N, C, H, W, K, outH, outW, spatialScale, samplingRatio, aligned);

    /// <inheritdoc/>
    public Task RoIPoolAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K,
        int outH, int outW, float spatialScale)
        => _core.RoIPoolAsync(input, boxes, output, N, C, H, W, K, outH, outW, spatialScale);

    /// <inheritdoc/>
    public Task PsRoIAlignAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K,
        int outH, int outW, int outputChannels, float spatialScale, int samplingRatio)
        => _core.PsRoIAlignAsync(input, boxes, output, N, C, H, W, K, outH, outW, outputChannels, spatialScale, samplingRatio);

    /// <inheritdoc/>
    public Task PsRoIPoolAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K,
        int outH, int outW, int outputChannels, float spatialScale)
        => _core.PsRoIPoolAsync(input, boxes, output, N, C, H, W, K, outH, outW, outputChannels, spatialScale);

    /// <inheritdoc/>
    public Task AmplitudeToDBAsync(IGpuBuffer input, IGpuBuffer output, int length, float minAmplitude, float topDb, bool clipTopDb)
        => _core.AmplitudeToDBAsync(input, output, length, minAmplitude, topDb, clipTopDb);

    /// <inheritdoc/>
    public Task MuLawEncodingAsync(IGpuBuffer input, IGpuBuffer output, int length, int qc)
        => _core.MuLawEncodingAsync(input, output, length, qc);

    /// <inheritdoc/>
    public Task MuLawDecodingAsync(IGpuBuffer input, IGpuBuffer output, int length, int qc)
        => _core.MuLawDecodingAsync(input, output, length, qc);

    /// <inheritdoc/>
    public Task ComputeDeltasAsync(IGpuBuffer input, IGpuBuffer output, int leading, int timeAxis, int winLength)
        => _core.ComputeDeltasAsync(input, output, leading, timeAxis, winLength);

    /// <inheritdoc/>
    public Task ResampleAsync(IGpuBuffer input, IGpuBuffer output, int leading, int inLen, int outLen, int up, int down, int halfWidth)
        => _core.ResampleAsync(input, output, leading, inLen, outLen, up, down, halfWidth);
}
#endif
