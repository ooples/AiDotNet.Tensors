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

    /// <summary>The largest block the fused kernel holds: bx_fwht_fused_block's shared tile is 512 floats.</summary>
    internal const int FusedMaxBlockSize = 512;

    /// <summary>One launch of the fused block kernel: a workgroup per block, and the CPU's float last-stage scale.</summary>
    internal readonly struct FusedLaunch
    {
        internal FusedLaunch(int numBlocks, float scale) { NumBlocks = numBlocks; Scale = scale; }
        internal int NumBlocks { get; }
        internal float Scale { get; }
    }

    /// <summary>
    /// Whether the fused shared-memory kernel covers this shape (contiguous blocks, <paramref name="inner"/> == 1, a
    /// power-of-two <paramref name="blockSize"/> up to <see cref="FusedMaxBlockSize"/>), with its launch. Every backend
    /// asks this one question, so they take the fused path for exactly the same shapes and stage the rest.
    /// </summary>
    internal static bool TryGetFusedLaunch(IGpuBuffer? input, IGpuBuffer? output, int outer, int axisLen, int inner, int blockSize,
        out FusedLaunch launch)
    {
        launch = default;
        if (!FusedShapeFits(outer, axisLen, inner, blockSize, out int numBlocks)) return false;
        if (input is null || output is null) return false;
        int count = checked(outer * axisLen);
        GpuBufferCapacity.Require(input, count, nameof(input));
        GpuBufferCapacity.Require(output, count, nameof(output));
        launch = new FusedLaunch(numBlocks, (float)(1.0 / Math.Sqrt(blockSize)));
        return true;
    }

    /// <summary>The widest workgroup any backend launches the fused kernel with.</summary>
    internal const int FusedMaxLanes = 256;

    /// <summary>
    /// The shape rule alone. A backend launching by thread count (HIP, OpenCL, Metal, WebGPU) asks for
    /// numBlocks x <see cref="FusedMaxLanes"/> threads, so a shape whose expanded count does not fit an int declines here and
    /// takes the staged path (which launches only half the elements), rather than overflowing at launch.
    /// </summary>
    internal static bool FusedShapeFits(int outer, int axisLen, int inner, int blockSize, out int numBlocks)
    {
        numBlocks = 0;
        if (inner != 1 || blockSize < 2 || blockSize > FusedMaxBlockSize || (blockSize & (blockSize - 1)) != 0)
            return false;
        if (outer < 1 || axisLen <= 0 || axisLen % blockSize != 0)
            return false;
        long blocks = (long)outer * (axisLen / blockSize);
        if (blocks * FusedMaxLanes > int.MaxValue)
            return false;
        numBlocks = (int)blocks;
        return true;
    }
}
