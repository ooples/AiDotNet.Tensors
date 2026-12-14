using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

public sealed partial class OpenClBackend : IFusedKlDivLossBackend
{
    void IFusedKlDivLossBackend.KlDivLossMean(IGpuBuffer input, IGpuBuffer target, IGpuBuffer scalarOutput, int size)
    {
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), size, "Size must be positive.");
        if (!_kernelCache.TryGetValue("kl_div_loss_reduce_sum", out var k))
            throw new GpuCapabilityUnavailableException("OpenCL kernel not found: kl_div_loss_reduce_sum");

        const int localSize = 256;
        int gridSize = Math.Min((size + localSize - 1) / localSize, 1024);
        if (gridSize == 1)
        {
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)target).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)scalarOutput).Buffer.Handle);
            k.SetArg(arg++, size);
            k.Execute1D(localSize, localSize);
            Scale(scalarOutput, scalarOutput, 1.0f / size, 1);
            return;
        }

        using var partials = AllocateBuffer(gridSize);
        {
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)target).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)partials).Buffer.Handle);
            k.SetArg(arg++, size);
            k.Execute1D(gridSize * localSize, localSize);
        }
        SumAxis(partials, scalarOutput, outerSize: 1, reduceSize: gridSize);
        Scale(scalarOutput, scalarOutput, 1.0f / size, 1);
    }
}
