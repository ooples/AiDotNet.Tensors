// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// The normalized block Fast Walsh-Hadamard transform on the device (<c>IEngine.TensorFastWalshHadamard</c>), run in
/// place as log2(blockSize) radix-2 stages of the shared <c>bx_fwht_stage</c> kernel.
/// </summary>
internal interface IFastWalshHadamardBackend
{
    /// <summary>
    /// Transforms <paramref name="data"/>, laid out as [<paramref name="outer"/>, <paramref name="axisLen"/>,
    /// <paramref name="inner"/>], in place along the middle axis in blocks of <paramref name="blockSize"/>.
    /// </summary>
    void FastWalshHadamard(IGpuBuffer data, int outer, int axisLen, int inner, int blockSize);

    /// <summary>
    /// Optional single-launch out-of-place fast path that reads <paramref name="input"/> and writes directly to
    /// <paramref name="output"/> without a preceding copy. Returns <c>false</c> when the backend should fall back to
    /// copy + <see cref="FastWalshHadamard"/>.
    /// </summary>
    bool TryFastWalshHadamardOutOfPlace(IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize);
}

/// <summary>The stage schedule every backend runs, so each one launches the same kernels with the same arguments.</summary>
internal static class FastWalshHadamardStages
{
    /// <summary>A launch of one stage: (h, scale), over <paramref name="threads"/> butterfly pairs.</summary>
    internal delegate void StageLauncher(int threads, int h, float scale);

    internal static void Run(IGpuBuffer data, int outer, int axisLen, int inner, int blockSize, StageLauncher launch)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (outer < 1) throw new ArgumentOutOfRangeException(nameof(outer));
        if (inner < 1) throw new ArgumentOutOfRangeException(nameof(inner));
        if (blockSize < 2 || (blockSize & (blockSize - 1)) != 0)
            throw new ArgumentOutOfRangeException(nameof(blockSize), blockSize, "blockSize must be a power of 2 >= 2.");
        if (axisLen <= 0 || axisLen % blockSize != 0)
            throw new ArgumentOutOfRangeException(nameof(axisLen), axisLen, "axisLen must be a positive multiple of blockSize.");
        int count = checked(outer * axisLen * inner);
        GpuBufferCapacity.Require(data, count, nameof(data));
        int threads = checked(outer * (axisLen / 2) * inner);
        // The CPU reference scales after its last stage in float: (float)(1.0 / Math.Sqrt(blockSize)).
        float lastScale = (float)(1.0 / Math.Sqrt(blockSize));
        for (int h = 1; h < blockSize; h <<= 1)
            launch(threads, h, (h << 1) == blockSize ? lastScale : 1f);
    }
}
