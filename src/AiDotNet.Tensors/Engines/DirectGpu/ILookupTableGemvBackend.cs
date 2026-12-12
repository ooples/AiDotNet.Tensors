// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using K = AiDotNet.Tensors.Engines.DirectGpu.BatchExecutionCudaKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Device capability for <c>IEngine.TensorLookupTableGemv</c>: computes a lookup-table matrix-vector product directly
/// from byte codebook indices without materializing the dense weight matrix.
/// </summary>
internal interface ILookupTableGemvBackend
{
    void LookupTableGemv(
        IGpuBuffer input,
        IGpuBuffer packedIndices,
        IGpuBuffer codebook,
        IGpuBuffer rowScales,
        IGpuBuffer output,
        int outFeatures,
        int inFeatures,
        int numGroups,
        int codebookSize,
        int vecDim);
}

/// <summary>
/// Portable dispatch helper shared across all DirectGpu backends for <see cref="ILookupTableGemvBackend"/>.
/// Guarantees 32-bit word alignment on <paramref name="packedIndices"/> so every backend language can read bytes via
/// 32-bit integer words safely.
/// </summary>
internal static class PortableLookupTableGemv
{
    internal static void Validate(
        IGpuBuffer input,
        IGpuBuffer packedIndices,
        IGpuBuffer codebook,
        IGpuBuffer rowScales,
        IGpuBuffer output,
        int outFeatures,
        int inFeatures,
        int numGroups,
        int codebookSize,
        int vecDim,
        out long indexBytes)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (packedIndices is null) throw new ArgumentNullException(nameof(packedIndices));
        if (codebook is null) throw new ArgumentNullException(nameof(codebook));
        if (rowScales is null) throw new ArgumentNullException(nameof(rowScales));
        if (output is null) throw new ArgumentNullException(nameof(output));
        if (outFeatures < 1) throw new ArgumentOutOfRangeException(nameof(outFeatures));
        if (inFeatures < 1) throw new ArgumentOutOfRangeException(nameof(inFeatures));
        if (vecDim < 1) throw new ArgumentOutOfRangeException(nameof(vecDim));
        int expectedGroups = checked((inFeatures + vecDim - 1) / vecDim);
        if (numGroups != expectedGroups)
            throw new ArgumentOutOfRangeException(nameof(numGroups), numGroups, $"Expected {expectedGroups} groups.");
        if (codebookSize < 1 || codebookSize > 256)
            throw new ArgumentOutOfRangeException(nameof(codebookSize));

        indexBytes = (long)outFeatures * numGroups;
        if (indexBytes > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(outFeatures), "Index matrix exceeds int32 indexing.");
        if (input.SizeInBytes < (long)inFeatures * sizeof(float))
            throw new ArgumentException("input buffer is too small.", nameof(input));
        if (packedIndices.SizeInBytes < indexBytes)
            throw new ArgumentException("packedIndices buffer is too small.", nameof(packedIndices));
        if (codebook.SizeInBytes < (long)codebookSize * vecDim * sizeof(float))
            throw new ArgumentException("codebook buffer is too small.", nameof(codebook));
        if (rowScales.SizeInBytes < (long)outFeatures * sizeof(float))
            throw new ArgumentException("rowScales buffer is too small.", nameof(rowScales));
        if (output.SizeInBytes < (long)outFeatures * sizeof(float))
            throw new ArgumentException("output buffer is too small.", nameof(output));
    }

    internal static void Run(
        IDirectGpuBackend backend,
        PortableGenericFft.Launcher launch,
        IGpuBuffer input,
        IGpuBuffer packedIndices,
        IGpuBuffer codebook,
        IGpuBuffer rowScales,
        IGpuBuffer output,
        int outFeatures,
        int inFeatures,
        int numGroups,
        int codebookSize,
        int vecDim)
    {
        Validate(input, packedIndices, codebook, rowScales, output,
            outFeatures, inFeatures, numGroups, codebookSize, vecDim, out long indexBytes);

        IGpuBuffer? scratch = null;
        try
        {
            var words = PortableFusedDecodeLinear.WholeWords(backend, packedIndices, indexBytes, out scratch);
            launch(K.LookupTableGemv, outFeatures,
                input, words, codebook, rowScales, output,
                outFeatures, inFeatures, numGroups, codebookSize, vecDim);
        }
        finally
        {
            scratch?.Dispose();
        }
    }
}
