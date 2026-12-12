// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

internal static partial class VulkanBatchExecutionKernels
{
    internal static readonly string LookupTableGemvShader = Shader(
        new[] { "r:x", "r:packedIndices:int", "r:codebook", "r:rowScales", "w:y" },
        "int outFeatures; int inFeatures; int numGroups; int codebookSize; int vecDim;", @"
void main() {
    int m = bx_gid();
    if (m >= outFeatures) return;
    float acc = 0.0;
    int rowBase = m * numGroups;
    int fullGroups = inFeatures / vecDim;
    for (int t = 0; t < fullGroups; t++) {
        int j = rowBase + t;
        int idx = (packedIndices[j >> 2] >> ((j & 3) * 8)) & 255;
        if (idx < codebookSize) {
            int cbBase = idx * vecDim;
            int kBase = t * vecDim;
            for (int d = 0; d < vecDim; d++) {
                acc += codebook[cbBase + d] * x[kBase + d];
            }
        }
    }
    if (fullGroups < numGroups) {
        int j = rowBase + fullGroups;
        int idx = (packedIndices[j >> 2] >> ((j & 3) * 8)) & 255;
        if (idx < codebookSize) {
            int cbBase = idx * vecDim;
            int kBase = fullGroups * vecDim;
            for (int d = 0; d < vecDim; d++) {
                int k = kBase + d;
                if (k < inFeatures) {
                    acc += codebook[cbBase + d] * x[k];
                }
            }
        }
    }
    y[m] = acc * rowScales[m];
}
");
}

public sealed partial class VulkanBackend : ILookupTableGemvBackend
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
    {
        PortableLookupTableGemv.Validate(
            input, packedIndices, codebook, rowScales, output,
            outFeatures, inFeatures, numGroups, codebookSize, vecDim, out long indexBytes);

        IGpuBuffer? scratch = null;
        try
        {
            var words = PortableFusedDecodeLinear.WholeWords(this, packedIndices, indexBytes, out scratch);
            GlslNaryOp(VulkanBatchExecutionKernels.LookupTableGemvShader,
                new[] { input, words, codebook, rowScales, output },
                outFeatures,
                new[] { Bits(outFeatures), Bits(inFeatures), Bits(numGroups), Bits(codebookSize), Bits(vecDim) });
        }
        finally
        {
            scratch?.Dispose();
        }
    }
}
