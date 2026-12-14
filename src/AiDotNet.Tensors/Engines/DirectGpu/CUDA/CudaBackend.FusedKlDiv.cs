using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

public sealed partial class CudaBackend : IFusedKlDivLossBackend
{
    unsafe void IFusedKlDivLossBackend.KlDivLossMean(IGpuBuffer input, IGpuBuffer target, IGpuBuffer scalarOutput, int size)
    {
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), size, "Size must be positive.");
        if (!_kernelCache.TryGetValue("kl_div_loss_reduce_sum", out var kernel))
            throw new GpuCapabilityUnavailableException("CUDA kernel not found: kl_div_loss_reduce_sum");

        using var _ = PushContext();
        const int blockSize = 256;
        int gridSize = Math.Min((size + blockSize - 1) / blockSize, 256);
        if (gridSize == 1)
        {
            IntPtr iPtr = input.Handle;
            IntPtr tPtr = target.Handle;
            IntPtr outPtr = scalarOutput.Handle;
            int n = size;
            void** args = stackalloc void*[4];
            args[0] = &iPtr;
            args[1] = &tPtr;
            args[2] = &outPtr;
            args[3] = &n;
            LaunchKernel(kernel, 1u, (uint)blockSize, args);
            Scale(scalarOutput, scalarOutput, 1.0f / size, 1);
            return;
        }

        using var partials = AllocateBufferUninitialized(gridSize);
        {
            IntPtr iPtr = input.Handle;
            IntPtr tPtr = target.Handle;
            IntPtr pPtr = partials.Handle;
            int n = size;
            void** args = stackalloc void*[4];
            args[0] = &iPtr;
            args[1] = &tPtr;
            args[2] = &pPtr;
            args[3] = &n;
            LaunchKernel(kernel, (uint)gridSize, (uint)blockSize, args);
        }
        SumAxis(partials, scalarOutput, outerSize: 1, reduceSize: gridSize);
        Scale(scalarOutput, scalarOutput, 1.0f / size, 1);
    }
}
