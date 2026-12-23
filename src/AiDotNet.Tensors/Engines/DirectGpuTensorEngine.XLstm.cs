using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    public override Tensor<T> XLstmScanForward<T>(Tensor<T> qProj, Tensor<T> kProj, Tensor<T> vProj,
        Tensor<T> iGate, Tensor<T> fGate, Tensor<T> oGate, int numHeads)
    {
        using var __gpuOp = EnterGpuOp();
        if (qProj is null || kProj is null || vProj is null || iGate is null || fGate is null || oGate is null)
            throw new ArgumentNullException(nameof(qProj));
        if (qProj.Rank != 3 || numHeads < 1 || qProj.Shape[2] < 1 || qProj.Shape[2] % numHeads != 0)
            throw new ArgumentException("Expected [batch, time, modelDim] and a positive head count dividing modelDim.");
        var inputs = new[] { qProj, kProj, vProj, iGate, fGate, oGate };
        int b = qProj.Shape[0], t = qProj.Shape[1], m = qProj.Shape[2], d = m / numHeads;
        for (int j = 1; j < inputs.Length; j++)
            if (inputs[j].Rank != 3 || inputs[j].Shape[0] != b || inputs[j].Shape[1] != t ||
                inputs[j].Shape[2] != (j < 3 ? m : numHeads))
                throw new ArgumentException("Incompatible xLSTM projection or gate shape.");
        // The base method records graph metadata only; replay dispatches back to this device implementation.
        // There is no double kernel, so the CPU engine computes that.
        if (GraphMode.IsActive || typeof(T) == typeof(double))
            return base.XLstmScanForward(qProj, kProj, vProj, iGate, fGate, oGate, numHeads);
        if (!TryGetBackend(out var backend))
            throw new NotSupportedException("DirectGpuTensorEngine xLSTM requires an available GPU backend.");
        if (typeof(T) != typeof(float) || backend is not IFusedLstmSequenceTraining fused)
            throw new NotSupportedException($"{backend.GetType().Name} xLSTM requires float tensors and a fused kernel launcher; requested {typeof(T).Name}.");
        GradientTape<T>.Current?.BindEngineIfUnset(this);
        OwnedBuffer q = default, k = default, v = default, ig = default, fg = default, og = default;
        OwnedBuffer state = default, y = default;
        Tensor<T> result;
        try
        {
            q = GetOrAllocateBuffer(backend, qProj);
            k = GetOrAllocateBuffer(backend, kProj);
            v = GetOrAllocateBuffer(backend, vProj);
            ig = GetOrAllocateBuffer(backend, iGate);
            fg = GetOrAllocateBuffer(backend, fGate);
            og = GetOrAllocateBuffer(backend, oGate);
            state = AllocateTransientScratch(backend, checked(b * numHeads * (t + 1) * (d * d + d + 1)), fullyWritten: true);
            y = AllocateFullyWrittenOutputBuffer(backend, qProj.Length);
            fused.StatefulLstmLauncher(BatchExecutionCudaKernels.XLstmTrainingForward, b * numHeads,
                q.Buffer, k.Buffer, v.Buffer, ig.Buffer, fg.Buffer, og.Buffer, y.Buffer, state.Buffer, b, t, m, numHeads);
            result = DeferTensorResult<T>(backend, y.Buffer, qProj.Length, (int[])qProj._shape.Clone());
            y.RelinquishOwnership();
        }
        finally
        {
            y.DisposeAfterQueuedUse(backend);
            state.DisposeAfterQueuedUse(backend);
            og.DisposeAfterQueuedUse(backend);
            fg.DisposeAfterQueuedUse(backend);
            ig.DisposeAfterQueuedUse(backend);
            v.DisposeAfterQueuedUse(backend);
            k.DisposeAfterQueuedUse(backend);
            q.DisposeAfterQueuedUse(backend);
        }
        DifferentiableOps.RecordIfActive("XLstmScan", result, inputs, XLstmScanBackward<T>, savedState: new object[] { numHeads });
        return result;
    }

    internal void XLstmDeviceBackward<T>(Tensor<T> gradient, Tensor<T>[] inputs, int heads,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend))
            throw new NotSupportedException("DirectGpuTensorEngine xLSTM backward requires an available GPU backend.");
        if (typeof(T) != typeof(float) || backend is not IFusedLstmSequenceTraining fused)
            throw new NotSupportedException($"{backend.GetType().Name} xLSTM backward requires float tensors and a fused kernel launcher; requested {typeof(T).Name}.");
        int b = inputs[0].Shape[0], t = inputs[0].Shape[1], m = inputs[0].Shape[2], d = m / heads;
        int n = inputs[0].Length, ng = inputs[3].Length;
        OwnedBuffer q = default, k = default, v = default, ig = default, fg = default, og = default, dy = default;
        OwnedBuffer state = default, adjoint = default, y = default, g = default;
        Tensor<T> packet;
        try
        {
            q = GetOrAllocateBuffer(backend, inputs[0]);
            k = GetOrAllocateBuffer(backend, inputs[1]);
            v = GetOrAllocateBuffer(backend, inputs[2]);
            ig = GetOrAllocateBuffer(backend, inputs[3]);
            fg = GetOrAllocateBuffer(backend, inputs[4]);
            og = GetOrAllocateBuffer(backend, inputs[5]);
            dy = GetOrAllocateBuffer(backend, gradient);
            state = AllocateTransientScratch(backend, checked(b * heads * (t + 1) * (d * d + d + 1)), fullyWritten: true);
            adjoint = AllocateTransientScratch(backend, checked(b * heads * (d * d + d + 1)), fullyWritten: true);
            y = AllocateTransientScratch(backend, n, fullyWritten: true);
            g = AllocateFullyWrittenOutputBuffer(backend, checked(3 * n + 3 * ng));
            // Recompute on device from the current replay inputs rather than retaining stale forward caches.
            fused.StatefulLstmLauncher(BatchExecutionCudaKernels.XLstmTrainingForward, b * heads,
                q.Buffer, k.Buffer, v.Buffer, ig.Buffer, fg.Buffer, og.Buffer, y.Buffer, state.Buffer, b, t, m, heads);
            fused.StatefulLstmLauncher(BatchExecutionCudaKernels.XLstmTrainingBackward, b * heads,
                q.Buffer, k.Buffer, v.Buffer, ig.Buffer, fg.Buffer, og.Buffer, dy.Buffer, state.Buffer,
                adjoint.Buffer, g.Buffer, b, t, m, heads);
            packet = DeferTensorResult<T>(backend, g.Buffer, 3 * n + 3 * ng, new[] { 3 * n + 3 * ng });
            g.RelinquishOwnership();
        }
        finally
        {
            g.DisposeAfterQueuedUse(backend);
            y.DisposeAfterQueuedUse(backend);
            adjoint.DisposeAfterQueuedUse(backend);
            state.DisposeAfterQueuedUse(backend);
            dy.DisposeAfterQueuedUse(backend);
            og.DisposeAfterQueuedUse(backend);
            fg.DisposeAfterQueuedUse(backend);
            ig.DisposeAfterQueuedUse(backend);
            v.DisposeAfterQueuedUse(backend);
            k.DisposeAfterQueuedUse(backend);
            q.DisposeAfterQueuedUse(backend);
        }
        for (int j = 0, offset = 0; j < inputs.Length; j++)
        {
            var value = Reshape(TensorNarrow(packet, 0, offset, inputs[j].Length), (int[])inputs[j]._shape.Clone());
            DifferentiableOps.AccumulateGrad(grads, inputs[j], value, this);
            offset += inputs[j].Length;
        }
    }
}
