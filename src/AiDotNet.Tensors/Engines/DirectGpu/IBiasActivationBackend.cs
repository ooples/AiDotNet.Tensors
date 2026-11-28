// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Fuses a linear layer's bias add and activation into a single device kernel pass across all six DirectGpu backends
/// (CUDA, HIP, OpenCL, Vulkan, Metal, and WebGPU).
/// </summary>
internal interface IBiasActivationBackend
{
    /// <summary><c>C = act(A + bias)</c> per row of [M, N], computed in one fused device kernel launch.
    /// False -- nothing launched -- when <paramref name="activation"/> is not fused by this backend.</summary>
    bool TryBiasAddActivation(IGpuBuffer A, IGpuBuffer bias, IGpuBuffer C, int M, int N, FusedActivationType activation);
}
