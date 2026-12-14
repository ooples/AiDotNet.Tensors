using System;
using static AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalNativeBindings;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

public sealed partial class MetalBackend : IFusedKlDivLossBackend
{
    internal const string FusedKlDivSource = @"
#include <metal_stdlib>
using namespace metal;

kernel void kl_div_reduce_sum(
    device const float* input [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device float* partialSums [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tgCount [[threadgroups_per_grid]])
{
    threadgroup float sdata[256];
    uint stride = tgCount * 256u;
    float sum = 0.0f;
    for (uint idx = tgid * 256u + tid; idx < size; idx += stride) {
        float t = target[idx];
        if (t > 0.0f) {
            sum += t * (log(t) - input[idx]);
        }
    }
    sdata[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partialSums[tgid] = sdata[0];
    }
}
";

    private IntPtr _fusedKlDivLibrary;

    void IFusedKlDivLossBackend.KlDivLossMean(IGpuBuffer input, IGpuBuffer target, IGpuBuffer scalarOutput, int size)
    {
        ThrowIfDisposed();
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), size, "Size must be positive.");
        if (input is not MetalGpuBuffer iBuffer || target is not MetalGpuBuffer tBuffer || scalarOutput is not MetalGpuBuffer oBuffer)
            throw new ArgumentException("Buffers must be MetalGpuBuffer");

        if (_fusedKlDivLibrary == IntPtr.Zero)
            _fusedKlDivLibrary = _shaderLibrary.CompileLibrary("FusedKlDiv", FusedKlDivSource);

        var pipeline = GetPipeline("FusedKlDiv", _fusedKlDivLibrary, "kl_div_reduce_sum");
        const int localSize = 256;
        int gridSize = Math.Min((size + localSize - 1) / localSize, 1024);
        var threadsPerGroup = new MTLSize((ulong)localSize, 1, 1);
        var threadgroups = new MTLSize((ulong)gridSize, 1, 1);

        if (gridSize == 1)
        {
            using (var encoder = _commandQueue.CreateScopedComputeEncoder())
            {
                encoder.SetPipelineState(pipeline.Handle);
                encoder.SetBuffer(iBuffer, 0);
                encoder.SetBuffer(tBuffer, 1);
                encoder.SetBuffer(oBuffer, 2);
                encoder.SetBytes((uint)size, 3);
                encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
            }
            Scale(scalarOutput, scalarOutput, 1.0f / size, 1);
            return;
        }

        using var partials = AllocateBuffer(gridSize);
        if (partials is not MetalGpuBuffer pBuffer)
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        using (var encoder = _commandQueue.CreateScopedComputeEncoder())
        {
            encoder.SetPipelineState(pipeline.Handle);
            encoder.SetBuffer(iBuffer, 0);
            encoder.SetBuffer(tBuffer, 1);
            encoder.SetBuffer(pBuffer, 2);
            encoder.SetBytes((uint)size, 3);
            encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
        }
        SumAxis(partials, scalarOutput, outerSize: 1, reduceSize: gridSize);
        Scale(scalarOutput, scalarOutput, 1.0f / size, 1);
    }
}
