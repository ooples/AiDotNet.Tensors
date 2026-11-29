// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Process-wide settings of the HIP backend's own matrix-core GEMM kernels (#1747): the tuned MFMA GEMM (CDNA) that
/// takes FP32 GEMMs hipBLAS does not, and the FP16 / BF16 / FP8 / MX GEMMs (MFMA on CDNA, WMMA on RDNA3/4) that the
/// engine's low-precision matrix multiplies route to.
/// </summary>
/// <remarks>
/// Before a backend first runs one of these kernels it checks that kernel against a CPU reference on a few shapes
/// (ragged edges, both tile tiers, split-K), and on any disagreement, compile failure or launch failure it stops using
/// it on that device, says so with a trace warning, and runs the previous path instead. Turning
/// <see cref="EnableTunedKernels"/> off skips them altogether.
/// </remarks>
public static class HipMatrixCoreOptions
{
    private static int _enableTunedKernels = 1;

    /// <summary>
    /// Whether HIP backends use the matrix-core GEMM kernels above (default true). Read on every GEMM, so a change
    /// applies to the next call; off, FP32 GEMMs run on the previous MFMA / tiled kernels and the low-precision
    /// matrix multiplies on their dequantize-then-FP32 path.
    /// </summary>
    public static bool EnableTunedKernels
    {
        get => System.Threading.Volatile.Read(ref _enableTunedKernels) != 0;
        set => System.Threading.Volatile.Write(ref _enableTunedKernels, value ? 1 : 0);
    }
}
