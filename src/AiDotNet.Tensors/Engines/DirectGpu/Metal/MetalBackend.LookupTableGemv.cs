// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

public sealed partial class MetalBackend : ILookupTableGemvBackend
{
    void ILookupTableGemvBackend.LookupTableGemv(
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
        => PortableLookupTableGemv.Run(this, LaunchBatch,
            input, packedIndices, codebook, rowScales, output,
            outFeatures, inFeatures, numGroups, codebookSize, vecDim);
}
