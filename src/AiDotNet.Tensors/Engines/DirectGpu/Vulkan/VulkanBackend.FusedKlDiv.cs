using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

public sealed partial class VulkanBackend : IFusedKlDivLossBackend
{
    void IFusedKlDivLossBackend.KlDivLossMean(IGpuBuffer input, IGpuBuffer target, IGpuBuffer scalarOutput, int size)
    {
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), size, "Size must be positive.");

        const int localSize = 256;
        int gridSize = Math.Min((size + localSize - 1) / localSize, 1024);
        var pushData = new uint[] { (uint)size };
        if (gridSize == 1)
        {
            GlslBinaryOp(VulkanGlslKernels.KlDivReduceSum, input, target, scalarOutput, localSize, pushData, sizeof(uint));
            Scale(scalarOutput, scalarOutput, 1.0f / size, 1);
            return;
        }

        using var partials = AllocateBuffer(gridSize);
        GlslBinaryOp(VulkanGlslKernels.KlDivReduceSum, input, target, partials, gridSize * localSize, pushData, sizeof(uint));
        SumAxis(partials, scalarOutput, outerSize: 1, reduceSize: gridSize);
        Scale(scalarOutput, scalarOutput, 1.0f / size, 1);
    }
}
