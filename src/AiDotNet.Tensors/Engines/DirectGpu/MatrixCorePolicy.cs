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
    // The test overrides, packed so a snapshot reads both at once: bit 0 fp32 set, bit 1 its value, bit 2 reduced set,
    // bit 3 its value.
    private const int Fp32Set = 1, Fp32Value = 2, ReducedSet = 4, ReducedValue = 8;
    private static int _overrides;

    private static void SetOverride(int setBit, int valueBit, bool? value)
    {
        int current, next;
        do
        {
            current = System.Threading.Volatile.Read(ref _overrides);
            next = current & ~(setBit | valueBit);
            if (value is { } v) next |= setBit | (v ? valueBit : 0);
        } while (System.Threading.Interlocked.CompareExchange(ref _overrides, next, current) != current);
    }

    /// <summary>Both switches as one state: each source (the overrides, the options) is read once.</summary>
    internal static (bool AllowFp32, bool AllowReducedPrecision) Snapshot()
    {
        int o = System.Threading.Volatile.Read(ref _overrides);
        int f = GpuBackendOptions.MatrixCoreFlags;
        bool fp32 = (o & Fp32Set) != 0 ? (o & Fp32Value) != 0 : (f & GpuBackendOptions.MatrixCoreGemmBit) != 0;
        bool reduced = (o & ReducedSet) != 0 ? (o & ReducedValue) != 0 : (f & GpuBackendOptions.MatrixCoreReducedPrecisionBit) != 0;
        return (fp32, reduced);
    }

    /// <summary>Matrix-unit GEMMs at all, fp32-product ones by default (<see cref="GpuBackendOptions.MatrixCoreGemm"/>,
    /// default on).</summary>
    public static bool AllowFp32
    {
        get => Snapshot().AllowFp32;
        set => SetOverride(Fp32Set, Fp32Value, value);
    }

    /// <summary>fp16-input matrix-unit GEMMs (<see cref="GpuBackendOptions.MatrixCoreReducedPrecision"/>, default off).</summary>
    public static bool AllowReducedPrecision
    {
        get => Snapshot().AllowReducedPrecision;
        set => SetOverride(ReducedSet, ReducedValue, value);
    }

    /// <summary>
    /// The precision a backend's matrix-unit GEMMs run at now, given the variants it built: none while
    /// <see cref="AllowFp32"/> (the master switch) is off; fp16 when it has them and reduced precision is opted into
    /// (they are the faster); else fp32 when it has them; else none (the fp32 FMA kernels). Both switches come from one
    /// <see cref="Snapshot"/>.
    /// </summary>
    internal static MatrixCorePrecision Select(bool fp32Built, bool fp16Built)
    {
        var (allowFp32, allowReduced) = Snapshot();
        if (!allowFp32) return MatrixCorePrecision.None;
        if (fp16Built && allowReduced) return MatrixCorePrecision.Fp16;
        if (fp32Built) return MatrixCorePrecision.Fp32;
        return MatrixCorePrecision.None;
    }

    /// <summary>Clears the overrides (tests).</summary>
    internal static void Reset()
    {
        System.Threading.Volatile.Write(ref _overrides, 0);
    }
}
