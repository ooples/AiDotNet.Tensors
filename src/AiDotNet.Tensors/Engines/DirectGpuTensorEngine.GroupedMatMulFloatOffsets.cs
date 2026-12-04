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

        using var aB = GetOrAllocateBuffer(backend, a);
        using var bB = GetWeightBufferPreferResident(backend, b, PersistentTensorRole.Weights);
        using var yB = AllocateFullyWrittenOutputBuffer(backend, m * n);
        bool ran;
        if (backend is IDeviceOffsetsGroupedGemmBackend device)
        {
            using var oB = GetOrAllocateBuffer(backend, offsets);
            ran = device.TryGroupedRowsGemmFloatEnds(aB.Buffer, bB.Buffer, yB.Buffer, oB.Buffer, g, m, n, k, transposeB);
        }
        else
        {
            ran = backend is IGroupedGemmBackend grouped
                && grouped.TryGroupedRowsGemm(aB.Buffer, bB.Buffer, yB.Buffer, HostFloatOffsets(offsets, m), m, n, k, transposeB, null, false);
        }
        if (!ran)
        {
            GpuLaunchProbe.OnFallback("GroupedRowsMatMulFloatOffsets", null);
            return base.GroupedRowsMatMulFloatOffsets(a, b, offsets, transposeB);
        }
        var result = DeferTensorResult<T>(backend, yB.Buffer, m * n, new[] { m, n });
        yB.RelinquishOwnership();
        return result;
    }

    /// <summary>The float-offsets per-group weight gradient on the device, without recording.</summary>
    internal override Tensor<T> GroupedRowsWeightGradFloatOffsets<T>(Tensor<T> a, Tensor<T> c, Tensor<T> offsets)
    {
        using var __gpuOp = EnterGpuOp();
        int g = offsets.Length, m = a._shape[0], k = a._shape[1], n = c._shape[1];
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend) || g == 0 || m == 0 || k == 0 || n == 0)
            return base.GroupedRowsWeightGradFloatOffsets(a, c, offsets);

        using var aB = GetOrAllocateBuffer(backend, a);
        using var cB = GetOrAllocateBuffer(backend, c);
        using var wB = AllocateFullyWrittenOutputBuffer(backend, g * k * n);
        bool ran;
        if (backend is IDeviceOffsetsGroupedGemmBackend device)
        {
            using var oB = GetOrAllocateBuffer(backend, offsets);
            ran = device.TryGroupedRowsWeightGradFloatEnds(aB.Buffer, cB.Buffer, wB.Buffer, oB.Buffer, g, m, k, n);
        }
        else
        {
            ran = backend is IGroupedGemmBackend grouped
                && grouped.TryGroupedRowsWeightGrad(aB.Buffer, cB.Buffer, wB.Buffer, HostFloatOffsets(offsets, m), m, k, n);
        }
        if (!ran)
        {
            GpuLaunchProbe.OnFallback("GroupedRowsWeightGradFloatOffsets", null);
            return base.GroupedRowsWeightGradFloatOffsets(a, c, offsets);
        }
        var result = DeferTensorResult<T>(backend, wB.Buffer, g * k * n, new[] { g, k, n });
        wB.RelinquishOwnership();
        return result;
    }
}
