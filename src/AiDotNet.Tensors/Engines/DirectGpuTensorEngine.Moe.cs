// Copyright (c) CrowdTrainer LLC. All rights reserved.
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    // The fused MoE on the device through IMoeKernelBackend (every backend): routing, sort, both projections and the
    // combine with no host read, every intermediate resident for the backward.
    internal override Tensor<T> MoeSwiGluForward<T>(Tensor<T> x, Tensor<T> scores, Tensor<T>? bias, Tensor<T> w1, Tensor<T> w3,
        Tensor<T> w2, int topK, int sequences, bool keepSaved, out Tensor<T> loads, out MoeSaved? saved)
    {
        using var __gpuOp = EnterGpuOp();
        ValidateMoe(x, scores, bias, w1, w3, w2, topK, sequences, out int n, out int d, out int g, out int f);
        var s = new MoeShape(n, d, g, topK, f, sequences);
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float) || !s.Admitted || !TryGetBackend(out var backend)
            || backend is not IMoeKernelBackend moe || !moe.MoeKernelsReady)
            return base.MoeSwiGluForward(x, scores, bias, w1, w3, w2, topK, sequences, keepSaved, out loads, out saved);

        using var xB = new QueuedLease(backend, GetOrAllocateBuffer(backend, x));
        using var sB = new QueuedLease(backend, GetOrAllocateBuffer(backend, scores));
        using var bB = bias is null ? (QueuedLease?)null : new QueuedLease(backend, GetWeightBufferPreferResident(backend, bias, PersistentTensorRole.Biases));
        // bf16-streamed expert banks are read as bf16 by the forward GEMMs (their kept device copies, or copies streamed
        // for this call), so no fp32 copy of a bank is made; any other weights go through their fp32 buffers.
        using var wBits = !keepSaved && moe.MoeBf16WeightGemm ? TryBf16WeightBits(backend, w1, w3, w2) : null;
        using var w1B = wBits is null ? new QueuedLease(backend, GetWeightBufferPreferResident(backend, w1, PersistentTensorRole.Weights)) : (QueuedLease?)null;
        using var w3B = wBits is null ? new QueuedLease(backend, GetWeightBufferPreferResident(backend, w3, PersistentTensorRole.Weights)) : (QueuedLease?)null;
        using var w2B = wBits is null ? new QueuedLease(backend, GetWeightBufferPreferResident(backend, w2, PersistentTensorRole.Weights)) : (QueuedLease?)null;
        var w1Buf = wBits?.Buffers[0] ?? w1B?.Buffer ?? throw new InvalidOperationException("No w1 buffer.");
        var w3Buf = wBits?.Buffers[1] ?? w3B?.Buffer ?? throw new InvalidOperationException("No w3 buffer.");
        var w2Buf = wBits?.Buffers[2] ?? w2B?.Buffer ?? throw new InvalidOperationException("No w2 buffer.");
        int nk = s.NK;
        OwnedBuffer ids = default, gates = default, ssum = default, perm = default, pos = default,
            ends = default, load = default, h13 = default, o = default, y = default;
        try
        {
            ids = AllocateFullyWrittenOutputBuffer(backend, nk);
            gates = AllocateFullyWrittenOutputBuffer(backend, nk);
            ssum = AllocateFullyWrittenOutputBuffer(backend, n);
            perm = AllocateFullyWrittenOutputBuffer(backend, nk);
            pos = AllocateFullyWrittenOutputBuffer(backend, nk);
            ends = AllocateFullyWrittenOutputBuffer(backend, g);
            load = AllocateFullyWrittenOutputBuffer(backend, sequences * g);
            h13 = AllocateFullyWrittenOutputBuffer(backend, nk * 2 * f);
            o = AllocateFullyWrittenOutputBuffer(backend, nk * d);
            y = AllocateFullyWrittenOutputBuffer(backend, n * d);
            PortableMoe.Forward(moe, s, xB.Buffer, sB.Buffer, bB?.Buffer, w1Buf, w3Buf, w2Buf, ids.Buffer,
                gates.Buffer, ssum.Buffer, perm.Buffer, pos.Buffer, ends.Buffer, load.Buffer, h13.Buffer, o.Buffer, y.Buffer,
                bf16Weights: wBits is not null);
            // The GEMMs that read the banks are queued: unpin the kept copies and hand the streamed slots back now
            // rather than at the end of the method (Dispose is idempotent; the using is then a no-op).
            wBits?.Dispose();
            Tensor<float> Keep(OwnedBuffer b, int count, int[] shape)
            {
                var t = DeferTensorResult<float>(backend, b.Buffer, count, shape);
                b.RelinquishOwnership();
                return t;
            }

            saved = null;
            if (keepSaved)
            {
                saved = new MoeSaved(n, d, g, topK, f, sequences)
                {
                    DeviceBackend = PlacementBackend ?? backend,
                    DIds = Keep(ids, nk, new[] { nk }), DGates = Keep(gates, nk, new[] { nk }), DSsum = Keep(ssum, n, new[] { n }),
                    DPerm = Keep(perm, nk, new[] { nk }), DPos = Keep(pos, nk, new[] { nk }), DEnds = Keep(ends, g, new[] { g }),
                    DH13 = Keep(h13, nk * 2 * f, new[] { nk, 2 * f }), DO = Keep(o, nk * d, new[] { nk, d }),
                };
            }

            loads = DeferTensorResult<T>(backend, load.Buffer, sequences * g, new[] { sequences, g });
            load.RelinquishOwnership();
            var result = DeferTensorResult<T>(backend, y.Buffer, n * d, new[] { n, d });
            y.RelinquishOwnership();
            return result;
        }
        finally
        {
            ids.DisposeAfterQueuedUse(backend); gates.DisposeAfterQueuedUse(backend); ssum.DisposeAfterQueuedUse(backend);
            perm.DisposeAfterQueuedUse(backend); pos.DisposeAfterQueuedUse(backend); ends.DisposeAfterQueuedUse(backend);
            load.DisposeAfterQueuedUse(backend); h13.DisposeAfterQueuedUse(backend); o.DisposeAfterQueuedUse(backend);
            y.DisposeAfterQueuedUse(backend);
        }
    }

    internal override (Tensor<T> Dx, Tensor<T> Ds, Tensor<T> Dw1, Tensor<T> Dw3, Tensor<T> Dw2) MoeSwiGluGradients<T>(
        Tensor<T> dy, Tensor<T> x, Tensor<T> w1, Tensor<T> w3, Tensor<T> w2, MoeSaved saved)
    {
        using var __gpuOp = EnterGpuOp();
        if (saved.DH13 is not { } savedH13) return base.MoeSwiGluGradients(dy, x, w1, w3, w2, saved);
        if (saved.DIds is not { } savedIds || saved.DGates is not { } savedGates || saved.DSsum is not { } savedSsum
            || saved.DPerm is not { } savedPerm || saved.DPos is not { } savedPos || saved.DEnds is not { } savedEnds
            || saved.DO is not { } savedO)
            throw new InvalidOperationException("The fused MoE saved state is incomplete.");
        if (!TryGetBackend(out var backend) || backend is not IMoeKernelBackend moe || !moe.MoeKernelsReady)
            throw new System.InvalidOperationException("The fused MoE forward ran on a device that is no longer available.");
        var s = saved.Shape;
        int n = s.N, d = s.D, g = s.G, f = s.F, nk = s.NK;
        using var dyB = new QueuedLease(backend, GetOrAllocateBuffer(backend, dy));
        using var xB = new QueuedLease(backend, GetOrAllocateBuffer(backend, x));
        using var w1B = new QueuedLease(backend, GetWeightBufferPreferResident(backend, w1, PersistentTensorRole.Weights));
        using var w3B = new QueuedLease(backend, GetWeightBufferPreferResident(backend, w3, PersistentTensorRole.Weights));
        using var w2B = new QueuedLease(backend, GetWeightBufferPreferResident(backend, w2, PersistentTensorRole.Weights));
        using var ids = new QueuedLease(backend, GetOrAllocateBuffer(backend, savedIds));
        using var gates = new QueuedLease(backend, GetOrAllocateBuffer(backend, savedGates));
        using var ssum = new QueuedLease(backend, GetOrAllocateBuffer(backend, savedSsum));
        using var perm = new QueuedLease(backend, GetOrAllocateBuffer(backend, savedPerm));
        using var pos = new QueuedLease(backend, GetOrAllocateBuffer(backend, savedPos));
        using var ends = new QueuedLease(backend, GetOrAllocateBuffer(backend, savedEnds));
        using var h13 = new QueuedLease(backend, GetOrAllocateBuffer(backend, savedH13));
        using var o = new QueuedLease(backend, GetOrAllocateBuffer(backend, savedO));
        OwnedBuffer dh13 = default, dxs = default, ds = default, dx = default, dw1 = default, dw3 = default, dw2 = default;
        try
        {
            dh13 = AllocateFullyWrittenOutputBuffer(backend, nk * 2 * f);
            dxs = AllocateFullyWrittenOutputBuffer(backend, nk * d);
            ds = AllocateFullyWrittenOutputBuffer(backend, n * g);
            dx = AllocateFullyWrittenOutputBuffer(backend, n * d);
            dw1 = AllocateFullyWrittenOutputBuffer(backend, g * d * f);
            dw3 = AllocateFullyWrittenOutputBuffer(backend, g * d * f);
            dw2 = AllocateFullyWrittenOutputBuffer(backend, g * f * d);
            PortableMoe.Backward(moe, s, dyB.Buffer, xB.Buffer, w1B.Buffer, w3B.Buffer, w2B.Buffer, ids.Buffer, gates.Buffer,
                ssum.Buffer, perm.Buffer, pos.Buffer, ends.Buffer, h13.Buffer, o.Buffer, ds.Buffer, dh13.Buffer, dxs.Buffer,
                dx.Buffer, dw1.Buffer, dw3.Buffer, dw2.Buffer);
            Tensor<T> Out(OwnedBuffer b, int count, int[] shape)
            {
                var t = DeferTensorResult<T>(backend, b.Buffer, count, shape);
                b.RelinquishOwnership();
                return t;
            }
            return (Out(dx, n * d, new[] { n, d }), Out(ds, n * g, new[] { n, g }), Out(dw1, g * d * f, new[] { g, d, f }),
                Out(dw3, g * d * f, new[] { g, d, f }), Out(dw2, g * f * d, new[] { g, f, d }));
        }
        finally
        {
            dh13.DisposeAfterQueuedUse(backend);
            dxs.DisposeAfterQueuedUse(backend);
            ds.DisposeAfterQueuedUse(backend); dx.DisposeAfterQueuedUse(backend); dw1.DisposeAfterQueuedUse(backend);
            dw3.DisposeAfterQueuedUse(backend); dw2.DisposeAfterQueuedUse(backend);
        }
    }
}
