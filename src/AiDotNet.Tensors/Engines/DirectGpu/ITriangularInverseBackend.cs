// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// A backend that inverts batched lower-triangular matrices on the device (the step a Cholesky inverse needs before its
/// GEMM). Backends without it leave <c>Linalg.CholeskyInverse</c> on the host path.
/// </summary>
internal interface ITriangularInverseBackend
{
    /// <summary>M = L⁻¹ for each lower-triangular n×n slice; false when the kernel is unavailable.</summary>
    bool TryLinalgLowerTriangularInverse(IGpuBuffer lower, IGpuBuffer inverse, int batchCount, int n);
}
