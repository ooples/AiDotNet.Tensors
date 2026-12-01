// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>The input precision of a matrix-unit GEMM (the accumulator is fp32 in every case).</summary>
internal enum MatrixCorePrecision
{
    /// <summary>No matrix-unit GEMM: the fp32 FMA kernels run.</summary>
    None,

    /// <summary>fp32 inputs: the products are fp32, as the FMA kernels'.</summary>
    Fp32,

    /// <summary>fp16 inputs (a 10-bit mantissa, TF32's): reduced precision, opt-in.</summary>
    Fp16,
}

/// <summary>
/// The precision policy of the matrix-unit GEMMs of the Vulkan, Metal, OpenCL and WebGPU backends, the counterpart of
/// <see cref="CUDA.CudaDispatchPolicy.AllowTF32"/>: fp32-product matrix units run while <see cref="AllowFp32"/>, and
/// reduced-precision (fp16-input) ones only when <see cref="AllowReducedPrecision"/> is opted into. Read at each launch.
/// </summary>
internal static class MatrixCorePolicy
{
    private static bool? _allowFp32Override;
    private static bool? _allowReducedOverride;

    /// <summary>Matrix-unit GEMMs at all, fp32-product ones by default (<see cref="GpuBackendOptions.MatrixCoreGemm"/>,
    /// default on).</summary>
    public static bool AllowFp32
    {
        get => _allowFp32Override ?? GpuBackendOptions.MatrixCoreGemm;
        set => _allowFp32Override = value;
    }

    /// <summary>fp16-input matrix-unit GEMMs (<see cref="GpuBackendOptions.MatrixCoreReducedPrecision"/>, default off).</summary>
    public static bool AllowReducedPrecision
    {
        get => _allowReducedOverride ?? GpuBackendOptions.MatrixCoreReducedPrecision;
        set => _allowReducedOverride = value;
    }

    /// <summary>
    /// The precision a backend's matrix-unit GEMMs run at now, given the variants it built: none while
    /// <see cref="AllowFp32"/> (the master switch) is off; fp16 when it has them and reduced precision is opted into
    /// (they are the faster); else fp32 when it has them; else none (the fp32 FMA kernels).
    /// </summary>
    internal static MatrixCorePrecision Select(bool fp32Built, bool fp16Built)
    {
        if (!AllowFp32) return MatrixCorePrecision.None;
        if (fp16Built && AllowReducedPrecision) return MatrixCorePrecision.Fp16;
        if (fp32Built) return MatrixCorePrecision.Fp32;
        return MatrixCorePrecision.None;
    }

    /// <summary>Clears the overrides (tests).</summary>
    internal static void Reset()
    {
        _allowFp32Override = null;
        _allowReducedOverride = null;
    }
}
