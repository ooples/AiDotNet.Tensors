// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading.Tasks;

namespace AiDotNet.Tensors.Engines.DirectGpu;

// Geometry, detection, RoI and audio kernels (#1811). Arguments mean what they mean on IGeometryBackend,
// IGeometryBackwardBackend, IDetectionBackend, IRoiBackend and IAudioBackend; every image is NCHW, row-major.
public partial interface IAwaitableGpuBackend
{
    /// <summary>
    /// A buffer holding the int32 values of <paramref name="data"/> (an index or code operand). The upload is queued,
    /// not waited on: the next operation on the device sees it.
    /// </summary>
    IGpuBuffer AllocateIntBuffer(int[] data);

    /// <summary>output[N, C, Hout, Wout] = input[N, C, Hin, Win] resized (mode: the <see cref="InterpolateMode"/> value).</summary>
    Task Interpolate2DAsync(IGpuBuffer input, IGpuBuffer output, int N, int C, int Hin, int Win, int Hout, int Wout,
        int mode, bool alignCorners);

    /// <summary>output[N, C, outH, outW] = input[N, C, H, W] sampled at grid[N, outH, outW, 2].</summary>
    Task GridSample2DAsync(IGpuBuffer input, IGpuBuffer grid, IGpuBuffer output, int N, int H, int W, int C,
        int outH, int outW, int mode, int padding, bool alignCorners);

    /// <summary>Accumulates the input gradient of <see cref="GridSample2DAsync"/> into <paramref name="gradInput"/>, which must start zeroed.</summary>
    Task GridSample2DBackwardInputAsync(IGpuBuffer gradOutput, IGpuBuffer grid, IGpuBuffer gradInput, int N, int H, int W,
        int C, int outH, int outW, int mode, int padding, bool alignCorners);

    /// <summary>gradGrid[N, outH, outW, 2] = the grid gradient of <see cref="GridSample2DAsync"/>.</summary>
    Task GridSample2DBackwardGridAsync(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer grid, IGpuBuffer gradGrid,
        int N, int H, int W, int C, int outH, int outW, int mode, int padding, bool alignCorners);

    /// <summary>grid[N, D, H, W, 3] = theta[N, 3, 4] applied to the normalized output coordinates.</summary>
    Task AffineGrid3DAsync(IGpuBuffer theta, IGpuBuffer grid, int N, int D, int H, int W, bool alignCorners);

    /// <summary>output[n, m] = IoU of xyxy boxesA[n, 4] and boxesB[m, 4].</summary>
    Task BoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m);

    /// <summary>output[n, m] = generalized IoU.</summary>
    Task GeneralizedBoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m);

    /// <summary>output[n, m] = distance IoU.</summary>
    Task DistanceBoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m);

    /// <summary>output[n, m] = complete IoU.</summary>
    Task CompleteBoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m);

    /// <summary>output[n] = the area of each xyxy box.</summary>
    Task BoxAreaAsync(IGpuBuffer boxes, IGpuBuffer output, int n);

    /// <summary>output[n, 4] = boxes[n, 4] converted between formats (0 xyxy, 1 xywh, 2 cxcywh).</summary>
    Task BoxConvertAsync(IGpuBuffer boxes, IGpuBuffer output, int n, int fromFormat, int toFormat);

    /// <summary>gradA[n, 4] and gradB[m, 4] of an IoU variant (0 IoU, 1 GIoU, 2 DIoU, 3 CIoU) given gradOutput[n, m].</summary>
    Task IouFamilyBackwardAsync(IGpuBuffer gradOutput, IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer gradA,
        IGpuBuffer gradB, int n, int m, int variant);

    /// <summary>output[K, C, outH, outW] = RoIAlign of input[N, C, H, W] over boxes[K, 5] (batch, x1, y1, x2, y2).</summary>
    Task RoIAlignAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K,
        int outH, int outW, float spatialScale, int samplingRatio, bool aligned);

    /// <summary>output[K, C, outH, outW] = RoI max pooling.</summary>
    Task RoIPoolAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K,
        int outH, int outW, float spatialScale);

    /// <summary>output[K, outputChannels, outH, outW] = position-sensitive RoIAlign.</summary>
    Task PsRoIAlignAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K,
        int outH, int outW, int outputChannels, float spatialScale, int samplingRatio);

    /// <summary>output[K, outputChannels, outH, outW] = position-sensitive RoI average pooling.</summary>
    Task PsRoIPoolAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K,
        int outH, int outW, int outputChannels, float spatialScale);

    /// <summary>output = 20 log10(max(input, minAmplitude)), floored at <paramref name="topDb"/> when <paramref name="clipTopDb"/>.</summary>
    Task AmplitudeToDBAsync(IGpuBuffer input, IGpuBuffer output, int length, float minAmplitude, float topDb, bool clipTopDb);

    /// <summary>output = the μ-law code (as a float holding an integer) of each sample, with qc quantization channels.</summary>
    Task MuLawEncodingAsync(IGpuBuffer input, IGpuBuffer output, int length, int qc);

    /// <summary>output = the sample of each int32 μ-law code in <paramref name="input"/>.</summary>
    Task MuLawDecodingAsync(IGpuBuffer input, IGpuBuffer output, int length, int qc);

    /// <summary>output[leading, timeAxis] = the delta (regression) coefficients over the last axis.</summary>
    Task ComputeDeltasAsync(IGpuBuffer input, IGpuBuffer output, int leading, int timeAxis, int winLength);

    /// <summary>output[leading, outLen] = input[leading, inLen] resampled by up/down with a windowed-sinc of halfWidth taps.</summary>
    Task ResampleAsync(IGpuBuffer input, IGpuBuffer output, int leading, int inLen, int outLen, int up, int down, int halfWidth);
}
