// Copyright (c) CrowdTrainer LLC. All rights reserved.
#if NET7_0_OR_GREATER
namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

internal static partial class WebGpuBatchExecutionKernels
{
    internal static readonly string LookupTableGemv = Shader(
        new[] { "r:x", "r:packedIndices:i32", "r:codebook", "r:rowScales", "rw:y" },
        "outFeatures: i32, inFeatures: i32, numGroups: i32, codebookSize: i32, vecDim: i32", Main + @"
    if (i >= p.outFeatures) { return; }
    var acc: f32 = 0.0;
    let rowBase = i * p.numGroups;
    let fullGroups = p.inFeatures / p.vecDim;
    for (var t = 0; t < fullGroups; t++) {
        let j = rowBase + t;
        let idx = (packedIndices[j >> 2u] >> (u32(j & 3) * 8u)) & 255;
        if (idx < p.codebookSize) {
            let cbBase = idx * p.vecDim;
            let kBase = t * p.vecDim;
            for (var d = 0; d < p.vecDim; d++) {
                acc += codebook[cbBase + d] * x[kBase + d];
            }
        }
    }
    if (fullGroups < p.numGroups) {
        let j = rowBase + fullGroups;
        let idx = (packedIndices[j >> 2u] >> (u32(j & 3) * 8u)) & 255;
        if (idx < p.codebookSize) {
            let cbBase = idx * p.vecDim;
            let kBase = fullGroups * p.vecDim;
            for (var d = 0; d < p.vecDim; d++) {
                let k = kBase + d;
                if (k < p.inFeatures) {
                    acc += codebook[cbBase + d] * x[k];
                }
            }
        }
    }
    y[i] = acc * rowScales[i];
}");
}

public sealed partial class WebGpuBackend : ILookupTableGemvBackend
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
#endif
