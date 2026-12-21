// Copyright (c) CrowdTrainer LLC. All rights reserved.
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    // The float-offsets grouped matmul on the device. A backend with IDeviceOffsetsGroupedGemmBackend (CUDA) reads the
    // offsets where they are, so nothing returns to the host and a captured step replays each step's routing. Other
    // backends read the offsets to the host once and run their IGroupedGemmBackend; without either, the CPU op runs.

    /// <summary>The float-offsets forward on the device, without recording.</summary>
    internal override Tensor<T> GroupedRowsMatMulFloatOffsets<T>(Tensor<T> a, Tensor<T> b, Tensor<T> offsets, bool transposeB)
    {
        using var __gpuOp = EnterGpuOp();
        var (g, m, k, n) = FloatOffsetsGroupedShape(a, b, offsets, transposeB);
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend) || m == 0 || n == 0 || k == 0)
            return base.GroupedRowsMatMulFloatOffsets(a, b, offsets, transposeB);

        using var aB = new QueuedLease(backend, GetOrAllocateBuffer(backend, a));
        using var bB = new QueuedLease(backend, GetWeightBufferPreferResident(backend, b, PersistentTensorRole.Weights));
        var yB = AllocateFullyWrittenOutputBuffer(backend, m * n);
        try
        {
            bool ran;
            if (backend is IDeviceOffsetsGroupedGemmBackend device)
            {
                using var oB = new QueuedLease(backend, GetOrAllocateBuffer(backend, offsets));
                ran = device.TryGroupedRowsGemmFloatEnds(aB.Buffer, bB.Buffer, yB.Buffer, oB.Buffer, g, m, n, k, transposeB, null, 0, false);
            }
            else
            {
                ran = backend is IGroupedGemmBackend grouped
                    && grouped.TryGroupedRowsGemm(aB.Buffer, bB.Buffer, yB.Buffer, HostFloatOffsets(offsets, m), m, n, k, transposeB, null, false);
            }
            if (!ran)
            {
                GpuLaunchProbe.OnFallback("GroupedRowsMatMulFloatOffsets", null);
                if (ThrowOnGpuKernelFallback)
                    throw new NotSupportedException("GroupedRowsMatMulFloatOffsets");
                return base.GroupedRowsMatMulFloatOffsets(a, b, offsets, transposeB);
            }
            var result = DeferTensorResult<T>(backend, yB.Buffer, m * n, new[] { m, n });
            yB.RelinquishOwnership();
            return result;
        }
        finally
        {
            yB.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>The float-offsets per-group weight gradient on the device, without recording.</summary>
    internal override Tensor<T> GroupedRowsWeightGradFloatOffsets<T>(Tensor<T> a, Tensor<T> c, Tensor<T> offsets)
    {
        using var __gpuOp = EnterGpuOp();
        int g = offsets.Length, m = a._shape[0], k = a._shape[1], n = c._shape[1];
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend) || g == 0 || m == 0 || k == 0 || n == 0)
            return base.GroupedRowsWeightGradFloatOffsets(a, c, offsets);

        using var aB = new QueuedLease(backend, GetOrAllocateBuffer(backend, a));
        using var cB = new QueuedLease(backend, GetOrAllocateBuffer(backend, c));
        var wB = AllocateFullyWrittenOutputBuffer(backend, g * k * n);
        try
        {
            bool ran;
            if (backend is IDeviceOffsetsGroupedGemmBackend device)
            {
                using var oB = new QueuedLease(backend, GetOrAllocateBuffer(backend, offsets));
                ran = device.TryGroupedRowsWeightGradFloatEnds(aB.Buffer, cB.Buffer, wB.Buffer, oB.Buffer, g, m, k, n, null, 0);
            }
            else
            {
                ran = backend is IGroupedGemmBackend grouped
                    && grouped.TryGroupedRowsWeightGrad(aB.Buffer, cB.Buffer, wB.Buffer, HostFloatOffsets(offsets, m), m, k, n);
            }
            if (!ran)
            {
                GpuLaunchProbe.OnFallback("GroupedRowsWeightGradFloatOffsets", null);
                if (ThrowOnGpuKernelFallback)
                    throw new NotSupportedException("GroupedRowsWeightGradFloatOffsets");
                return base.GroupedRowsWeightGradFloatOffsets(a, c, offsets);
            }
            var result = DeferTensorResult<T>(backend, wB.Buffer, g * k * n, new[] { g, k, n });
            wB.RelinquishOwnership();
            return result;
        }
        finally
        {
            wB.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>
    /// Gather -> float-offsets grouped matmul -> ReLU as one launch: the gathered rows are read in the GEMM's
    /// prologue and the ReLU applied in its epilogue, so neither intermediate is written. Other backends compose.
    /// </summary>
    internal override Tensor<T> GroupedRowsMatMulGatherActFloatOffsets<T>(Tensor<T> table, Tensor<T>? gatherIndices, Tensor<T> b,
        Tensor<T> offsets, bool relu)
    {
        using var __gpuOp = EnterGpuOp();
        int m = gatherIndices is null ? table._shape[0] : gatherIndices.Length;
        int k = table._shape[1], g = b._shape[0], n = b._shape[2];
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend) || backend is not IDeviceOffsetsGroupedGemmBackend device
            || table.Rank != 2 || b.Rank != 3 || b._shape[1] != k || offsets.Length != g
            || (gatherIndices is not null && gatherIndices.Rank != 1) || m == 0 || n == 0 || k == 0)
            return base.GroupedRowsMatMulGatherActFloatOffsets(table, gatherIndices, b, offsets, relu);

        using var aB = new QueuedLease(backend, GetOrAllocateBuffer(backend, table));
        using var bB = new QueuedLease(backend, GetWeightBufferPreferResident(backend, b, PersistentTensorRole.Weights));
        using var oB = new QueuedLease(backend, GetOrAllocateBuffer(backend, offsets));
        var yB = AllocateFullyWrittenOutputBuffer(backend, m * n);
        try
        {
            bool ran;
            if (gatherIndices is null)
                ran = device.TryGroupedRowsGemmFloatEnds(aB.Buffer, bB.Buffer, yB.Buffer, oB.Buffer, g, m, n, k, false, null, 0, relu);
            else
            {
                using var iB = new QueuedLease(backend, GetOrAllocateBuffer(backend, gatherIndices));
                ran = device.TryGroupedRowsGemmFloatEnds(aB.Buffer, bB.Buffer, yB.Buffer, oB.Buffer, g, m, n, k, false, iB.Buffer, table._shape[0], relu);
            }
            if (!ran)
            {
                GpuLaunchProbe.OnFallback("GroupedRowsMatMulGatherActFloatOffsets", null);
                if (ThrowOnGpuKernelFallback)
                    throw new NotSupportedException("GroupedRowsMatMulGatherActFloatOffsets");
                return base.GroupedRowsMatMulGatherActFloatOffsets(table, gatherIndices, b, offsets, relu);
            }
            var result = DeferTensorResult<T>(backend, yB.Buffer, m * n, new[] { m, n });
            yB.RelinquishOwnership();
            return result;
        }
        finally
        {
            yB.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>The gathered-rows per-group weight gradient as one launch (the gathered rows are never written).</summary>
    internal override Tensor<T> GroupedRowsWeightGradGatherFloatOffsets<T>(Tensor<T> table, Tensor<T> gatherIndices, Tensor<T> c,
        Tensor<T> offsets)
    {
        using var __gpuOp = EnterGpuOp();
        int g = offsets.Length, m = gatherIndices.Length, k = table._shape[1], n = c._shape[1];
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend) || backend is not IDeviceOffsetsGroupedGemmBackend device
            || table.Rank != 2 || gatherIndices.Rank != 1 || c.Rank != 2 || c._shape[0] != m || g == 0 || m == 0 || k == 0 || n == 0)
            return base.GroupedRowsWeightGradGatherFloatOffsets(table, gatherIndices, c, offsets);

        using var aB = new QueuedLease(backend, GetOrAllocateBuffer(backend, table));
        using var iB = new QueuedLease(backend, GetOrAllocateBuffer(backend, gatherIndices));
        using var cB = new QueuedLease(backend, GetOrAllocateBuffer(backend, c));
        using var oB = new QueuedLease(backend, GetOrAllocateBuffer(backend, offsets));
        var wB = AllocateFullyWrittenOutputBuffer(backend, g * k * n);
        try
        {
            if (!device.TryGroupedRowsWeightGradFloatEnds(aB.Buffer, cB.Buffer, wB.Buffer, oB.Buffer, g, m, k, n, iB.Buffer, table._shape[0]))
            {
                GpuLaunchProbe.OnFallback("GroupedRowsWeightGradGatherFloatOffsets", null);
                if (ThrowOnGpuKernelFallback)
                    throw new NotSupportedException("GroupedRowsWeightGradGatherFloatOffsets");
                return base.GroupedRowsWeightGradGatherFloatOffsets(table, gatherIndices, c, offsets);
            }
            var result = DeferTensorResult<T>(backend, wB.Buffer, g * k * n, new[] { g, k, n });
            wB.RelinquishOwnership();
            return result;
        }
        finally
        {
            wB.DisposeAfterQueuedUse(backend);
        }
    }
}
