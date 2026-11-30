// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Which bf16 weight copies a GPU engine keeps on the device under its bf16 weight budget
/// (<see cref="DirectGpuTensorEngine.Bf16WeightDeviceBudgetBytes"/>).
/// </summary>
public enum Bf16WeightResidency
{
    /// <summary>The least recently used copies are evicted to admit a new one.</summary>
    LeastRecentlyUsed = 0,

    /// <summary>
    /// The copies admitted while the budget had room stay; a weight that does not fit is streamed for each use and not
    /// kept. Suited to a forward that reads every weight once per pass in a fixed order, where least-recently-used
    /// eviction keeps none of them.
    /// </summary>
    KeepAdmitted = 1,
}
