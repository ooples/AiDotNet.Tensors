using System;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <inheritdoc />
    /// <remarks>The kernel is NEWEST-FIRST: <c>weight[:, 0]</c> weights the current input, the reverse of
    /// PyTorch/HF conv1d and <see cref="IEngine.DepthwiseConv1D{T}"/>; to use their weights, reverse the tap axis.</remarks>
    public override Tensor<T> CausalConv1dStep<T>(Tensor<T> history, Tensor<T> input, Tensor<T> weight, Tensor<T>? bias, bool silu)
    {
        // The fused kernel records no tape node: a recorded (differentiable) step runs the composed ops.
        if (GraphMode.IsActive || Autodiff.DifferentiableOps.IsRecording<T>()) return base.CausalConv1dStep(history, input, weight, bias, silu);
        var (taps, batch, channels) = ValidateCausalConv1dStep(history, input, weight, bias);
        if (typeof(T) != typeof(float) || taps == 0 || taps > ICausalConv1dStepBackend.Limits.MaxTaps || IsPartialView(history))
            return base.CausalConv1dStep(history, input, weight, bias, silu);
        // The lease comes before the backend lookup: strict lease checking asserts it on TryGetBackend.
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not ICausalConv1dStepBackend step)
            return base.CausalConv1dStep(history, input, weight, bias, silu);
        // The history's own persistent buffer, holding its current value: the kernel shifts it in place.
        var historyBuffer = PinInputResident(history) ?? throw new InvalidOperationException("The history could not be made device-resident.");
        using var x = new QueuedLease(backend, GetOrAllocateBuffer(backend, input));
        using var w = new QueuedLease(backend, GetWeightBufferPreferResident(backend, weight, PersistentTensorRole.Weights));
        using var b = new QueuedLease(backend, bias is null ? default : GetWeightBufferPreferResident(backend, bias, PersistentTensorRole.Biases));
        var output = AllocateFullyWrittenOutputBuffer(backend, batch * channels);   // every element written
        try
        {
            step.CausalConv1dStep(historyBuffer, x.Buffer, w.Buffer, bias is null ? null : b.Buffer, output.Buffer, taps, batch, channels, silu);
            history.IncrementVersion();
            BindResidentBuffer(history, historyBuffer, backend);
            var result = DeferTensorResult<T>(backend, output.Buffer, batch * channels, new[] { batch, channels });
            output.RelinquishOwnership();
            return result;
        }
        finally
        {
            output.DisposeAfterQueuedUse(backend);
        }
    }
}
