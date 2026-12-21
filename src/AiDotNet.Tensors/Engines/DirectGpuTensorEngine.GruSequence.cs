// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <summary>
    /// The fused GRU sequence on the device (#1568): the shared gru_p_ / gru_rb_ kernels on every backend, with a recorded
    /// node whose backward runs on the device too. Before this a GRU ran one timestep and one op at a time (11-13x slower
    /// than PyTorch to train on CUDA). Float only; other types, and a backend that cannot launch the kernels, take the host
    /// path.
    /// </summary>
    public override Tensor<T> GruSequenceForward<T>(Tensor<T> input, Tensor<T>? h0, Tensor<T> wIh, Tensor<T> wHh,
        Tensor<T>? bIh, Tensor<T>? bHh, out Tensor<T> finalHidden, bool returnSequences = false, bool resetAfter = true)
    {
        using var __gpuOp = EnterGpuOp();
        var (batch, seqLen, inputSize, hidden) = ValidateGruSequence(input, h0, wIh, wHh, bIh, bHh);
        // Compiled training: one device node with a direct backward (TryRecordGruSequenceTrain); a model that reads only
        // the final state gets a node whose output is h_T and whose backward takes that gradient alone.
        if (GraphMode.IsActive && !GraphMode.IsInferenceTrace && resetAfter && seqLen > 0 && batch > 0 && inputSize > 0
            && GraphMode.Current is { } trainScope
            && TryRecordGruSequenceTrain(trainScope, input, h0, wIh, wHh, bIh, bHh, lastStepOnly: !returnSequences) is { } recorded)
        {
            finalHidden = returnSequences ? Reshape(TensorNarrow(recorded, 1, seqLen - 1, 1), new[] { batch, hidden }) : recorded;
            return recorded;
        }
        // Graph capture records the host op's lazy node, whose replay runs this engine eagerly. An empty extent has
        // nothing to launch and the kernels require positive ones: the host path returns the empty result.
        if (seqLen == 0 || batch == 0 || inputSize == 0 || GraphMode.IsActive || typeof(T) != typeof(float)
            || !TryGetBackend(out var backend) || backend is not IFusedLstmSequenceTraining fused)
            return base.GruSequenceForward(input, h0, wIh, wHh, bIh, bHh, out finalHidden, returnSequences, resetAfter);
        var sequence = GruSequenceOnDevice(backend, fused, input, h0, wIh, wHh, bIh, bHh, batch, seqLen, hidden, resetAfter)
            ?? GruSequenceRecorded(input, h0, wIh, wHh, bIh, bHh, batch, seqLen, hidden, resetAfter);
        return GruSequenceOutputs(sequence, batch, seqLen, hidden, returnSequences, out finalHidden);
    }

    // Null when the backend cannot launch the kernels (the caller takes the host path).
    private Tensor<T>? GruSequenceOnDevice<T>(IDirectGpuBackend backend, IFusedLstmSequenceTraining fused,
        Tensor<T> input, Tensor<T>? h0, Tensor<T> wIh, Tensor<T> wHh, Tensor<T>? bIh, Tensor<T>? bHh,
        int batch, int seqLen, int hidden, bool resetAfter)
    {
        int inFeatures = input.Shape[2];
        var (allHSize, gatesSize, ghnSize, rhSize) = PortableGruSequence.CacheSizes(seqLen, batch, hidden);
        OwnedBuffer x = default, hInit = default, wi = default, wh = default, bi = default, bh = default;
        OwnedBuffer y = default, allH = default, gates = default, ghn = default, rh = default;
        try
        {
            x = GetOrAllocateBuffer(backend, input);
            hInit = h0 is null ? ZeroBuffer(backend, batch * hidden) : GetOrAllocateBuffer(backend, h0);
            wi = GetWeightBufferPreferResident(backend, wIh, PersistentTensorRole.Weights);
            wh = GetWeightBufferPreferResident(backend, wHh, PersistentTensorRole.Weights);
            bi = bIh is null ? ZeroBuffer(backend, 3 * hidden) : GetWeightBufferPreferResident(backend, bIh, PersistentTensorRole.Biases);
            bh = bHh is null ? ZeroBuffer(backend, 3 * hidden) : GetWeightBufferPreferResident(backend, bHh, PersistentTensorRole.Biases);
            y = AllocateFullyWrittenOutputBuffer(backend, batch * seqLen * hidden);
            allH = AllocateFullyWrittenOutputBuffer(backend, allHSize);
            gates = AllocateFullyWrittenOutputBuffer(backend, gatesSize);
            ghn = AllocateFullyWrittenOutputBuffer(backend, ghnSize);
            if (!resetAfter) rh = AllocateFullyWrittenOutputBuffer(backend, rhSize);
            // The backend's GRU sequence (CUDA's fused kernels; the portable ones elsewhere); the caches are the same.
            if (resetAfter && backend is IFusedGruSequence fusedGru)
                fusedGru.GruForwardSequence(x.Buffer, hInit.Buffer, wi.Buffer, wh.Buffer, bi.Buffer, bh.Buffer, y.Buffer,
                    allH.Buffer, gates.Buffer, ghn.Buffer, seqLen, batch, inFeatures, hidden, hFinal: null);
            else
                PortableGruSequence.Forward(backend, fused.StatefulLstmLauncher, x.Buffer, hInit.Buffer, wi.Buffer, wh.Buffer,
                    bi.Buffer, bh.Buffer, y.Buffer, allH.Buffer, gates.Buffer, ghn.Buffer, resetAfter ? null : rh.Buffer,
                    seqLen, batch, inFeatures, hidden, resetAfter);

            var sequence = DeferTensorResult<T>(backend, y.Buffer, batch * seqLen * hidden, new[] { batch, seqLen, hidden });
            y.RelinquishOwnership();
            if (!DifferentiableOps.IsRecording<T>())
            {
                // No backward will read the caches (about 5x the output): back to the pool once the forward has run,
                // not when a collection finalizes them.
                return sequence;
            }
            // The caches live as long as the recorded node: owned tensors over their buffers.
            var allHTensor = DeferTensorResult<float>(backend, allH.Buffer, allHSize, new[] { allHSize });
            var gatesTensor = DeferTensorResult<float>(backend, gates.Buffer, gatesSize, new[] { gatesSize });
            var ghnTensor = DeferTensorResult<float>(backend, ghn.Buffer, ghnSize, new[] { ghnSize });
            var rhTensor = resetAfter ? null : DeferTensorResult<float>(backend, rh.Buffer, rhSize, new[] { rhSize });
            allH.RelinquishOwnership(); gates.RelinquishOwnership(); ghn.RelinquishOwnership();
            if (!resetAfter) rh.RelinquishOwnership();

            var inputs = GruSequenceInputs(input, h0, wIh, wHh, bIh, bHh, out var present);
            DifferentiableOps.RecordIfActive("GruSequenceForward", sequence, inputs, GruSequenceBackwardOnDevice<T>,
                new object[]
                {
                    new[] { batch, seqLen, inFeatures, hidden }, present, allHTensor, gatesTensor, ghnTensor,
                    resetAfter, rhTensor ?? (object)resetAfter,
                });
            return sequence;
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("GruSequenceForward", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
        finally
        {
            // No-ops for any buffer whose ownership was relinquished to a returned/saved tensor.
            rh.DisposeAfterQueuedUse(backend);
            ghn.DisposeAfterQueuedUse(backend);
            gates.DisposeAfterQueuedUse(backend);
            allH.DisposeAfterQueuedUse(backend);
            y.DisposeAfterQueuedUse(backend);
            bh.DisposeAfterQueuedUse(backend);
            bi.DisposeAfterQueuedUse(backend);
            wh.DisposeAfterQueuedUse(backend);
            wi.DisposeAfterQueuedUse(backend);
            hInit.DisposeAfterQueuedUse(backend);
            x.DisposeAfterQueuedUse(backend);
        }
    }

    private static OwnedBuffer ZeroBuffer(IDirectGpuBackend backend, int length)
    {
        var buffer = AllocateTransientScratch(backend, length, fullyWritten: true);
        backend.Fill(buffer.Buffer, 0f, length);
        return buffer;
    }

    private static void GruSequenceBackwardOnDevice<T>(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (!engine.TryGet<DirectGpuTensorEngine>(out var gpu) || !gpu.TryGetBackend(out var backend)
            || backend is not IFusedLstmSequenceTraining fused)
            throw new InvalidOperationException("A device GRU node must be differentiated by the GPU engine that recorded it.");
        var dims = (int[])savedState[0];
        var present = (GruOptionalInputs)savedState[1];
        var allH = (Tensor<float>)savedState[2];
        var gates = (Tensor<float>)savedState[3];
        var ghn = (Tensor<float>)savedState[4];
        bool resetAfter = (bool)savedState[5];
        var rhTensor = savedState[6] as Tensor<float>;
        int batch = dims[0], seqLen = dims[1], inFeatures = dims[2], hidden = dims[3], g3 = 3 * hidden;
        var (input, h0, wIh, wHh, bIh, bHh) = UnpackGruSequenceInputs(inputs, present);

        OwnedBuffer gy = default, cH = default, cG = default, cN = default, cR = default;
        OwnedBuffer x = default, wi = default, wh = default;
        OwnedBuffer dx = default, dh0 = default, dwi = default, dwh = default, dbi = default, dbh = default;
        try
        {
            gy = gpu.GetOrAllocateBuffer(backend, gradOutput);
            cH = gpu.GetOrAllocateBuffer(backend, allH);
            cG = gpu.GetOrAllocateBuffer(backend, gates);
            cN = gpu.GetOrAllocateBuffer(backend, ghn);
            cR = rhTensor is null ? default : gpu.GetOrAllocateBuffer(backend, rhTensor);
            x = gpu.GetOrAllocateBuffer(backend, input);
            wi = gpu.GetWeightBufferPreferResident(backend, wIh, PersistentTensorRole.Weights);
            wh = gpu.GetWeightBufferPreferResident(backend, wHh, PersistentTensorRole.Weights);
            dx = AllocateFullyWrittenOutputBuffer(backend, batch * seqLen * inFeatures);
            dh0 = h0 is null
                ? AllocateTransientScratch(backend, batch * hidden, fullyWritten: true)
                : AllocateFullyWrittenOutputBuffer(backend, batch * hidden);
            dwi = AllocateFullyWrittenOutputBuffer(backend, g3 * inFeatures);
            dwh = AllocateFullyWrittenOutputBuffer(backend, g3 * hidden);
            dbi = bIh is null
                ? AllocateTransientScratch(backend, g3, fullyWritten: true)
                : AllocateFullyWrittenOutputBuffer(backend, g3);
            dbh = bHh is null
                ? AllocateTransientScratch(backend, g3, fullyWritten: true)
                : AllocateFullyWrittenOutputBuffer(backend, g3);
            if (resetAfter && backend is IFusedGruSequence fusedGru)
                fusedGru.GruBackwardSequence(gy.Buffer, cH.Buffer, cG.Buffer, cN.Buffer, wi.Buffer, wh.Buffer, x.Buffer,
                    dx.Buffer, dh0.Buffer, dwi.Buffer, dwh.Buffer, dbi.Buffer, dbh.Buffer, seqLen, batch, inFeatures, hidden, lastStepOnly: false);
            else
                PortableGruSequence.Backward(backend, fused.StatefulLstmLauncher, gy.Buffer, cH.Buffer, cG.Buffer, cN.Buffer,
                    rhTensor is null ? null : cR.Buffer, wi.Buffer, wh.Buffer, x.Buffer, dx.Buffer, dh0.Buffer, dwi.Buffer,
                    dwh.Buffer, dbi.Buffer, dbh.Buffer, seqLen, batch, inFeatures, hidden, resetAfter: resetAfter);
            Tensor<T> Result(OwnedBuffer buffer, int length, int[] shape)
            {
                var tensor = gpu.DeferTensorResult<T>(backend, buffer.Buffer, length, shape);
                buffer.RelinquishOwnership();
                return tensor;
            }
            DifferentiableOps.AccumulateGrad(grads, input, Result(dx, batch * seqLen * inFeatures, new[] { batch, seqLen, inFeatures }), engine);
            if (h0 is not null) DifferentiableOps.AccumulateGrad(grads, h0, Result(dh0, batch * hidden, new[] { batch, hidden }), engine);
            DifferentiableOps.AccumulateGrad(grads, wIh, Result(dwi, g3 * inFeatures, new[] { g3, inFeatures }), engine);
            DifferentiableOps.AccumulateGrad(grads, wHh, Result(dwh, g3 * hidden, new[] { g3, hidden }), engine);
            if (bIh is not null) DifferentiableOps.AccumulateGrad(grads, bIh, Result(dbi, g3, new[] { g3 }), engine);
            if (bHh is not null) DifferentiableOps.AccumulateGrad(grads, bHh, Result(dbh, g3, new[] { g3 }), engine);
        }
        finally
        {
            dbh.DisposeAfterQueuedUse(backend);
            dbi.DisposeAfterQueuedUse(backend);
            dwh.DisposeAfterQueuedUse(backend);
            dwi.DisposeAfterQueuedUse(backend);
            dh0.DisposeAfterQueuedUse(backend);
            dx.DisposeAfterQueuedUse(backend);
            wh.DisposeAfterQueuedUse(backend);
            wi.DisposeAfterQueuedUse(backend);
            x.DisposeAfterQueuedUse(backend);
            cR.DisposeAfterQueuedUse(backend);
            cN.DisposeAfterQueuedUse(backend);
            cG.DisposeAfterQueuedUse(backend);
            cH.DisposeAfterQueuedUse(backend);
            gy.DisposeAfterQueuedUse(backend);
        }
    }
}
