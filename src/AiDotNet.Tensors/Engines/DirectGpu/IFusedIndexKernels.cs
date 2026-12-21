// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Fused index kernels (#1154): class gather / scatter and float-id embedding in one launch each. Where a backend lacks
/// them its flag is false and the engine composes the same result from the generic device ops; the operations are
/// called only after their flag reported true. <see cref="HasWhereSelectKernel"/> is false only where the where-select
/// kernel failed to compile.
/// </summary>
internal interface IFusedIndexKernels
{
    bool HasClassGatherKernels { get; }

    bool HasFloatIdEmbeddingKernels { get; }

    bool HasWhereSelectKernel { get; }

    void GatherClassValues(IGpuBuffer values, IGpuBuffer classIndices, IGpuBuffer output, int rows, int numClasses);

    void ScatterClassGrad(IGpuBuffer gradOutput, IGpuBuffer classIndices, IGpuBuffer grad, int rows, int numClasses);

    void EmbeddingFromFloatIds(IGpuBuffer ids, IGpuBuffer table, IGpuBuffer output, int numIndices, int embeddingDim, int vocabSize);

    void EmbeddingBackwardFromFloatIds(IGpuBuffer gradOutput, IGpuBuffer ids, IGpuBuffer gradTable, int numIndices, int embeddingDim, int vocabSize);

    /// <summary>
    /// Bit-deterministic float-id embedding backward. <paramref name="links"/> is int scratch of
    /// <see cref="FloatIdEmbeddingLinks.Length"/>(numIndices) elements: next-position links [0, N), first flags
    /// [N, 2N), and the bitonic sort permutation [2N, 2N + P) where P is the next power of two &gt;= N.
    /// </summary>
    void EmbeddingBackwardFromFloatIdsDeterministic(IGpuBuffer gradOutput, IGpuBuffer ids, IGpuBuffer links, IGpuBuffer gradTable, int numIndices, int embeddingDim, int vocabSize);
}

/// <summary>Scratch layout of the deterministic float-id embedding backward's links buffer.</summary>
internal static class FloatIdEmbeddingLinks
{
    /// <summary>Bitonic sort width: the next power of two &gt;= <paramref name="numIndices"/> (1 when N &lt;= 1).</summary>
    internal static int SortSize(int numIndices)
    {
        int p = 1;
        while (p < numIndices) p = checked(p * 2);
        return p;
    }

    /// <summary>Total int elements: links (N) + first flags (N) + sort permutation (P).</summary>
    internal static int Length(int numIndices) => checked(2 * numIndices + SortSize(numIndices));
}
