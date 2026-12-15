// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

public sealed partial class CudaBackend : ILookupTableGemvBackend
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
            outFeatures, inFeatures, numGroups, codebookSize, vecDim, out _);

        if (TryGetLookupTableGemvWarp(codebookSize, vecDim, out var warpKernel))
        {
            LaunchLookupTableGemvWarp(
                warpKernel, input, packedIndices, codebook, rowScales, output,
                outFeatures, inFeatures, numGroups, codebookSize, vecDim);
            return;
        }

        PortableLookupTableGemv.Run(this, LaunchBatchKernel,
            input, packedIndices, codebook, rowScales, output,
            outFeatures, inFeatures, numGroups, codebookSize, vecDim);
    }

    /// <summary>The warp kernel's shared codebook holds 4096 floats; larger codebooks take the portable kernel.</summary>
    internal const int LookupTableGemvWarpCodebookFloats = 4096;

    /// <summary>Whether a GEMV with this codebook runs the warp-per-row kernel (else the portable one).</summary>
    internal bool UsesLookupTableGemvWarp(int codebookSize, int vecDim) => TryGetLookupTableGemvWarp(codebookSize, vecDim, out _);

    private bool TryGetLookupTableGemvWarp(int codebookSize, int vecDim, out IntPtr kernel)
    {
        kernel = IntPtr.Zero;
        return (long)codebookSize * vecDim <= LookupTableGemvWarpCodebookFloats
            && _kernelCache.TryGetValue(BatchExecutionCudaKernels.LookupTableGemvWarp, out kernel);
    }

    private unsafe void LaunchLookupTableGemvWarp(
        IntPtr kernel,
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
        const uint threadsPerBlock = 128; // 4 warps = 4 output rows per block
        uint gridDim = (uint)((outFeatures + 3) / 4);

        using var _ = PushContext();
        IntPtr inPtr = input.Handle;
        IntPtr idxPtr = packedIndices.Handle;
        IntPtr cbPtr = codebook.Handle;
        IntPtr scPtr = rowScales.Handle;
        IntPtr outPtr = output.Handle;
        void** args = stackalloc void*[10];
        args[0] = &inPtr;
        args[1] = &idxPtr;
        args[2] = &cbPtr;
        args[3] = &scPtr;
        args[4] = &outPtr;
        args[5] = &outFeatures;
        args[6] = &inFeatures;
        args[7] = &numGroups;
        args[8] = &codebookSize;
        args[9] = &vecDim;
        LaunchKernel(kernel, gridDim, threadsPerBlock, args);
    }
}
