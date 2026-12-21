using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <inheritdoc/>
    /// <remarks>
    /// Runs on the device as log2(blockSize) in-place radix-2 stages of the shared <c>bx_fwht_stage</c> kernel, on all
    /// six backends. The result stays device-resident, and the op records the same tape node as the CPU engine (the
    /// normalized transform is its own vector-Jacobian product). A graph capture records the op through the CPU
    /// engine, as every compiled op does.
    /// </remarks>
    public override Tensor<T> TensorFastWalshHadamard<T>(Tensor<T> input, int blockSize = 64, int axis = -1)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));
        if (typeof(T) != typeof(float) || GraphMode.IsActive)
            return base.TensorFastWalshHadamard(input, blockSize, axis);

        int d = ValidateFastWalshHadamard(input, blockSize, axis, out int outer, out int axisLen, out int inner);
        int length = input.Length;
        if (length == 0)
            return base.TensorFastWalshHadamard(input, blockSize, axis);

        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not IFastWalshHadamardBackend fwht)
            return base.TensorFastWalshHadamard(input, blockSize, axis);

        Tensor<T> result;
        OwnedBuffer source = default, output = default;
        try
        {
            source = GetOrAllocateBuffer(backend, input);
            output = AllocateFullyWrittenOutputBuffer(backend, length);
            if (!fwht.TryFastWalshHadamardOutOfPlace(source.Buffer, output.Buffer, outer, axisLen, inner, blockSize))
            {
                backend.Copy(source.Buffer, output.Buffer, length);
                fwht.FastWalshHadamard(output.Buffer, outer, axisLen, inner, blockSize);
            }
            result = DeferTensorResult<T>(backend, output.Buffer, length, (int[])input._shape.Clone());
            output.RelinquishOwnership();
        }
        catch (NotSupportedException capabilityGap)
        {
            // A device whose stage kernel did not compile reports the gap and runs the transform on the CPU.
            GpuLaunchProbe.OnFallback("TensorFastWalshHadamard", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorFastWalshHadamard(input, blockSize, axis);
        }
        finally
        {
            output.DisposeAfterQueuedUse(backend);
            source.DisposeAfterQueuedUse(backend);
        }

        DifferentiableOps.RecordUnary(
            "TensorFastWalshHadamard",
            result,
            input,
            FastWalshHadamardBackward<T>,
            new object[] { blockSize, d });
        return result;
    }
}
