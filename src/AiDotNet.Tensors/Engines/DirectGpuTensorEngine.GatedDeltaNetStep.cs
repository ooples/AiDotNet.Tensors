using System;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <inheritdoc />
    public override Tensor<T> GatedDeltaNetStep<T>(Tensor<T> state, Tensor<T> query, Tensor<T> key, Tensor<T> value,
        Tensor<T> alpha, Tensor<T> beta, GatedDeltaRule rule)
    {
        // The fused kernel records no tape node: a recorded (differentiable) step runs the composed ops.
        if (GraphMode.IsActive || Autodiff.DifferentiableOps.IsRecording<T>()) return base.GatedDeltaNetStep(state, query, key, value, alpha, beta, rule);
        var (rows, dv, dk) = ValidateGatedDeltaNetStep(state, query, key, value, alpha, beta, rule);
        if (typeof(T) != typeof(float) || IsPartialView(state))
            return base.GatedDeltaNetStep(state, query, key, value, alpha, beta, rule);
        // The lease comes before the backend lookup: strict lease checking asserts it on TryGetBackend.
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not IGatedDeltaNetStepBackend step)
            return base.GatedDeltaNetStep(state, query, key, value, alpha, beta, rule);
        // The state's own persistent buffer, holding its current value: the kernel writes it in place.
        var stateBuffer = PinInputResident(state) ?? throw new InvalidOperationException("The state could not be made device-resident.");
        using var q = new QueuedLease(backend, GetOrAllocateBuffer(backend, query));
        using var k = new QueuedLease(backend, GetOrAllocateBuffer(backend, key));
        using var v = new QueuedLease(backend, GetOrAllocateBuffer(backend, value));
        using var a = new QueuedLease(backend, GetOrAllocateBuffer(backend, alpha));
        using var b = new QueuedLease(backend, GetOrAllocateBuffer(backend, beta));
        var output = AllocateFullyWrittenOutputBuffer(backend, rows * dv);   // every element written
        var (keyScale, decayFirst) = GatedDeltaRuleTerms(rule, dk);
        try
        {
            step.GatedDeltaNetStep(stateBuffer, q.Buffer, k.Buffer, v.Buffer, a.Buffer, b.Buffer, output.Buffer, rows, dv, dk,
                (float)keyScale, decayFirst);
            state.IncrementVersion();
            BindResidentBuffer(state, stateBuffer, backend);
            var result = DeferTensorResult<T>(backend, output.Buffer, rows * dv, new[] { rows, dv });
            output.RelinquishOwnership();
            return result;
        }
        finally
        {
            output.DisposeAfterQueuedUse(backend);
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// The composed step (backends without the fused kernel) computes the new state with device ops; it is copied into
    /// the state's own device buffer on the device instead of being downloaded into the host copy.
    /// </remarks>
    private protected override void WriteStepStateInPlace<T>(Tensor<T> state, Tensor<T> next)
    {
        // A recorded step writes through the host contract (CopyLeafFrom), which keeps the tape link to the new state.
        if (typeof(T) == typeof(float) && !Autodiff.DifferentiableOps.IsRecording<T>() && state.IsContiguous && !IsPartialView(state)
            && next.Length == state.Length)
            AssignStateInPlace(state, next);
        else
            base.WriteStepStateInPlace(state, next);
    }
}
