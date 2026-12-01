using System;
using System.Linq;
using System.Text.RegularExpressions;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

// Metal simdgroup_matrix MoE GEMMs. The library is compiled by MetalShaderCompilationTests ("MoeMatrixCore") wherever
// Apple's Metal compiler is installed; the parity tests need an Apple7+ or Mac2 GPU.
public partial class MoeMatrixCoreTests
{
    [Fact]
    public void Metal_library_defines_every_matrix_core_kernel_once()
    {
        string source = MatrixCoreMoeKernels.GetMetalSource();
        Assert.Contains("#include <metal_simdgroup_matrix>", source);
        var defined = Regex.Matches(source, @"kernel\s+void\s+(\w+)\s*\(").Cast<Match>().Select(m => m.Groups[1].Value).ToList();
        Assert.Equal(MatrixCoreMoeKernels.GetMetalKernelNames().OrderBy(n => n, StringComparer.Ordinal),
            defined.OrderBy(n => n, StringComparer.Ordinal));
        // Within a 16 KB threadgroup budget (the result tile, which the staged operands share).
        Assert.Equal(16384, MatrixCoreMoeKernels.MetalSharedFloats * sizeof(float));
        Assert.Contains("simdgroup_half8x8", source);
        Assert.Contains("simdgroup_float8x8 ma[4]", source);
    }

    private static MetalBackend SimdgroupMatrixOrSkip()
    {
        Skip.IfNot(System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX),
            "Metal is only available on macOS.");
        var backend = new MetalBackend();
        if (!backend.IsAvailable)
        {
            backend.Dispose();
            Skip.If(true, "Metal is not available.");
        }
        if (!backend.SupportsSimdgroupMatrix)
        {
            string name = backend.DeviceName;
            backend.Dispose();
            Skip.If(true, $"The Metal device '{name}' has no SIMD-group matrices (needs the Apple7+ or Mac2 family).");
        }
        return backend;
    }

    [SkippableTheory]
    [MemberData(nameof(MoeFusedPortTests.Shapes), MemberType = typeof(MoeFusedPortTests))]
    public void Metal_simdgroup_matrix_fp32_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        using var backend = SimdgroupMatrixOrSkip();
        using (Policy(matrixCores: true, reducedPrecision: false))
        {
            Assert.Equal(MatrixCorePrecision.Fp32, backend.MoeMatrixCorePrecision);
            CheckMatrixCore(backend, n, d, g, k, f, b, empty, Fp32Tolerance);
        }
    }

    [SkippableTheory]
    [MemberData(nameof(MoeFusedPortTests.Shapes), MemberType = typeof(MoeFusedPortTests))]
    public void Metal_simdgroup_matrix_fp16_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        using var backend = SimdgroupMatrixOrSkip();
        using (Policy(matrixCores: true, reducedPrecision: true))
        {
            Assert.Equal(MatrixCorePrecision.Fp16, backend.MoeMatrixCorePrecision);
            CheckMatrixCore(backend, n, d, g, k, f, b, empty, Fp16Tolerance);
        }
    }

    [SkippableFact]
    public void Metal_simdgroup_matrix_non_finite_expert_weights_stay_in_their_expert()
    {
        using var backend = SimdgroupMatrixOrSkip();
        foreach (bool fp16 in new[] { false, true })
            using (Policy(matrixCores: true, reducedPrecision: fp16))
            {
                Assert.Equal(fp16 ? MatrixCorePrecision.Fp16 : MatrixCorePrecision.Fp32, backend.MoeMatrixCorePrecision);
                MoeFusedPortTests.CheckNonFiniteExpert(backend, fp16 ? Fp16Tolerance : Fp32Tolerance);
            }
    }

    // MatrixCoreGemm off: the FMA kernels, as before.
    [SkippableFact]
    public void Metal_matrix_core_gemms_turn_off_with_the_policy()
    {
        using var backend = SimdgroupMatrixOrSkip();
        using (Policy(matrixCores: false, reducedPrecision: false))
            Assert.False(((IMoeKernelBackend)backend).MoeTensorCoreGemm);
    }
}
