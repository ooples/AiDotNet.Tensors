// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Device-predicated finiteness flag, halting mask, deterministic Top-K mask, and device-scalar AdamW update kernels
/// implemented natively across all six DirectGpu backends without host readbacks.
/// </summary>
internal interface IDevicePredicatedMaskBackend
{
    bool TryAccumulateFiniteFlag(IGpuBuffer data, IGpuBuffer isFiniteFlagInt32, int count);

    bool TryComputePredicatedHaltingMask(IGpuBuffer haltingScores, IGpuBuffer activeMaskOut, int count, float threshold);

    bool TryComputePredicatedTopKMask(IGpuBuffer scores, IGpuBuffer topKMaskOut, int rows, int cols, int k);

    bool TryExecuteDeviceScalarAdamW(
        IGpuBuffer param,
        IGpuBuffer grad,
        IGpuBuffer expAvg,
        IGpuBuffer expAvgSq,
        IGpuBuffer scheduleScalars,
        IGpuBuffer isFiniteFlagInt32,
        int count,
        float epsilon);
}
