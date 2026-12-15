using System;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.Tensors.Engines;

/// <summary>The CPU kernel that runs a reduced-precision (BF16 or FP16 operand, FP32 accumulation) product.</summary>
public enum CpuReducedPrecisionKernel
{
    /// <summary>The precision has no reduced-precision kernel (FP32 and wider).</summary>
    None,
    /// <summary>Managed loops: no x64 AVX2, no dynamic code, or a .NET Framework / .NET Standard build.</summary>
    Managed,
    /// <summary>AVX2 + FMA machine kernel that widens BF16 to FP32 in registers.</summary>
    Avx2Bf16,
    /// <summary>AVX2 + FMA machine kernel that widens FP16 to FP32 in registers with F16C.</summary>
    Avx2F16c,
    /// <summary>AVX-512-BF16 machine kernel (VDPBF16PS: native BF16 dot products).</summary>
    Avx512Bf16,
    /// <summary>AVX-512F machine kernel that widens FP16 with VCVTPH2PS and accumulates with FP32 FMA.</summary>
    Avx512F16c,
    /// <summary>AMX-BF16 tile kernel (TDPBF16PS) for products of at least 64 in each dimension, AVX-512-BF16 or AVX2 below.</summary>
    AmxBf16,
}

/// <summary>
/// Reports which reduced-precision CPU GEMM and convolution kernels this machine runs, and whether they beat FP32.
/// The kernel is chosen from the ISA detected at startup; nothing is configured.
/// </summary>
public static class CpuReducedPrecision
{
    /// <summary>The CPU and OS support AVX2 and FMA.</summary>
    public static bool HasAvx2Fma => ReducedPrecisionIsa.Avx2Fma;
    /// <summary>The CPU supports F16C (FP16 &lt;-&gt; FP32 conversion).</summary>
    public static bool HasF16c => ReducedPrecisionIsa.F16c;
    /// <summary>
    /// The CPU and OS support AVX-512F. Read from CPUID and XCR0; when dynamic code cannot run XGETBV, the runtime's
    /// OS-aware AVX-512F check decides the OS part.
    /// </summary>
    public static bool HasAvx512F => ReducedPrecisionIsa.Avx512F;
    /// <summary>The CPU supports AVX-512-BF16 (VDPBF16PS) and the OS saves AVX-512 state.</summary>
    public static bool HasAvx512Bf16 => ReducedPrecisionIsa.Avx512Bf16;
    /// <summary>
    /// The CPU supports AVX-512-FP16. Its arithmetic accumulates in FP16, so the FP16 kernel does not use it and
    /// widens to FP32 instead; it is reported for completeness.
    /// </summary>
    public static bool HasAvx512Fp16 => ReducedPrecisionIsa.Avx512Fp16;
    /// <summary>
    /// The CPU supports AMX-BF16 and AMX-TILE and the OS enables the tile state in XCR0 (read with XGETBV, which needs
    /// dynamic code). This query requests nothing; on Linux the per-process tile-data permission is requested only
    /// when an AMX product is selected (<see cref="GetKernel"/>, <see cref="IsFasterThanFloat32"/> or a BF16 GEMM),
    /// and the AVX-512-BF16 or AVX2 kernel runs if it is refused.
    /// </summary>
    public static bool HasAmxBf16 => ReducedPrecisionIsa.AmxSupported;

    /// <summary>The kernel a large product in <paramref name="precision"/> runs on this machine.</summary>
    public static CpuReducedPrecisionKernel GetKernel(PrecisionMode precision)
    {
        switch (precision)
        {
            case PrecisionMode.BFloat16:
                if (ReducedPrecisionGemm.Select(ReducedPrecisionFormat.BFloat16, int.MaxValue, int.MaxValue, int.MaxValue)
                    == ReducedPrecisionKernelKind.Amx)
                    return CpuReducedPrecisionKernel.AmxBf16;
                return ReducedPrecisionGemm.BestVectorKernel(ReducedPrecisionFormat.BFloat16) switch
                {
                    ReducedPrecisionKernelKind.Avx512 => CpuReducedPrecisionKernel.Avx512Bf16,
                    ReducedPrecisionKernelKind.Avx2 => CpuReducedPrecisionKernel.Avx2Bf16,
                    _ => CpuReducedPrecisionKernel.Managed,
                };
            case PrecisionMode.Float16:
                return ReducedPrecisionGemm.BestVectorKernel(ReducedPrecisionFormat.Float16) switch
                {
                    ReducedPrecisionKernelKind.Avx512 => CpuReducedPrecisionKernel.Avx512F16c,
                    ReducedPrecisionKernelKind.Avx2 => CpuReducedPrecisionKernel.Avx2F16c,
                    _ => CpuReducedPrecisionKernel.Managed,
                };
            default:
                return CpuReducedPrecisionKernel.None;
        }
    }

    /// <summary>
    /// Whether a product in <paramref name="precision"/> computes faster than in FP32 on this machine: true only
    /// for BF16 on a CPU with native BF16 dot products (AMX-BF16 or AVX-512-BF16). The AVX2 and AVX-512F kernels
    /// widen to FP32 and run FP32 FMAs, so they halve operand memory but do not compute faster; FP16 has no
    /// FP32-accumulating native product on x86 and reports false.
    /// <para>The native BF16 instructions treat BF16 subnormal operands as zero and flush subnormal results, as other
    /// native BF16 GEMMs do; a product whose only contributions involve BF16 subnormals (below about 1.2e-38) can
    /// differ from the widening kernels.</para>
    /// </summary>
    public static bool IsFasterThanFloat32(PrecisionMode precision)
        => GetKernel(precision) is CpuReducedPrecisionKernel.AmxBf16 or CpuReducedPrecisionKernel.Avx512Bf16;

    /// <summary>A one-line summary of the detected features and the chosen kernels.</summary>
    public static string Describe()
        => $"AVX2+FMA={HasAvx2Fma} F16C={HasF16c} AVX-512F={HasAvx512F} AVX-512-BF16={HasAvx512Bf16} "
            + $"AVX-512-FP16={HasAvx512Fp16} AMX-BF16={HasAmxBf16}; BF16 kernel={GetKernel(PrecisionMode.BFloat16)}, "
            + $"FP16 kernel={GetKernel(PrecisionMode.Float16)}";
}
