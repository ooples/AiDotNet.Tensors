using System;
using System.Linq;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The matrix-unit variants of the fused MoE layer's expert-grouped GEMMs on the backends other than CUDA and HIP
/// (<see cref="MatrixCoreMoeKernels"/>, <see cref="MatrixCorePolicy"/>): against the host reference on
/// <see cref="MoeFusedPortTests.Shapes"/>, the non-finite-expert isolation case, the precision policy and the shader
/// builds.
/// </summary>
/// <remarks>
/// Tolerances follow the input precision. The fp16-input GEMMs round every operand to a 10-bit mantissa (TF32's, so the
/// bound is the CUDA TF32 tests' 3e-3 of the largest value: a relative rounding of 2^-11 per operand over sums of up to
/// 128 terms of mixed sign); the fp32-input ones form fp32 products and differ from the FMA kernels only in summation
/// order, so they keep the FMA kernels' 1e-4.
/// </remarks>
[Collection("DirectGpuSerial")]
public partial class MoeMatrixCoreTests
{
    internal const double Fp16Tolerance = 3e-3;
    internal const double Fp32Tolerance = 1e-4;

    private static readonly string[] GemmNames =
        { MoeKernelTemplate.Up, MoeKernelTemplate.Down, MoeKernelTemplate.DAct, MoeKernelTemplate.DX };

    /// <summary>Sets the matrix-core policy until disposed.</summary>
    internal static IDisposable Policy(bool matrixCores, bool reducedPrecision)
    {
        MatrixCorePolicy.AllowFp32 = matrixCores;
        MatrixCorePolicy.AllowReducedPrecision = reducedPrecision;
        return new ResetPolicy();
    }

    private sealed class ResetPolicy : IDisposable
    {
        public void Dispose() => MatrixCorePolicy.Reset();
    }

    /// <summary>Runs the full forward and backward through a recording launcher and checks every grouped GEMM launched
    /// its matrix-core kernel.</summary>
    internal static void CheckMatrixCore(IDirectGpuBackend backend, int n, int d, int g, int k, int f, int b, int empty,
        double tolerance)
    {
        var moe = Assert.IsAssignableFrom<IMoeKernelBackend>(backend);
        Assert.True(moe.MoeTensorCoreGemm, "the matrix-core GEMMs are not selected");
        var recording = new MoeFusedPortTests.RecordingMoeBackend(moe);
        MoeFusedPortTests.Check(backend, n, d, g, k, f, b, empty, recording, gemmTolerance: tolerance);
        foreach (var name in GemmNames)
        {
            Assert.Contains(name + MoeKernelTemplate.TensorCoreSuffix, recording.Launched);
            Assert.DoesNotContain(name, recording.Launched);
        }
    }

    [Fact]
    public void Launch_names_resolve_to_the_variant_the_policy_selects()
    {
        string up = MoeKernelTemplate.Up + MoeKernelTemplate.TensorCoreSuffix;
        string upBf16 = up + MoeKernelTemplate.Bf16WeightSuffix;
        Assert.Equal(up, MatrixCoreMoeKernels.ResolveLaunch(up, MatrixCorePrecision.Fp32));
        Assert.Equal(up + MatrixCoreMoeKernels.Fp16Suffix, MatrixCoreMoeKernels.ResolveLaunch(up, MatrixCorePrecision.Fp16));
        Assert.Equal(MoeKernelTemplate.Up, MatrixCoreMoeKernels.ResolveLaunch(up, MatrixCorePrecision.None));
        Assert.Equal(MoeKernelTemplate.Up + MoeKernelTemplate.Bf16WeightSuffix,
            MatrixCoreMoeKernels.ResolveLaunch(upBf16, MatrixCorePrecision.None));
        Assert.Equal(MoeKernelTemplate.WUp, MatrixCoreMoeKernels.ResolveLaunch(MoeKernelTemplate.WUp, MatrixCorePrecision.Fp16));
    }

    [Fact]
    public void Policy_keeps_fp32_by_default_and_reduced_precision_is_opt_in()
    {
        MatrixCorePolicy.Reset();
        Assert.False(GpuBackendOptions.MatrixCoreReducedPrecision);
        Assert.Equal(MatrixCorePrecision.Fp32, MatrixCorePolicy.Select(fp32Built: true, fp16Built: true));
        Assert.Equal(MatrixCorePrecision.None, MatrixCorePolicy.Select(fp32Built: false, fp16Built: true));
        using (Policy(matrixCores: true, reducedPrecision: true))
        {
            Assert.Equal(MatrixCorePrecision.Fp16, MatrixCorePolicy.Select(fp32Built: true, fp16Built: true));
            Assert.Equal(MatrixCorePrecision.Fp16, MatrixCorePolicy.Select(fp32Built: false, fp16Built: true));
            Assert.Equal(MatrixCorePrecision.Fp32, MatrixCorePolicy.Select(fp32Built: true, fp16Built: false));
        }
        using (Policy(matrixCores: false, reducedPrecision: true))
            Assert.Equal(MatrixCorePrecision.None, MatrixCorePolicy.Select(fp32Built: true, fp16Built: true));
    }

    [Fact]
    public void Intel_sub_group_size_prefers_8_then_16()
    {
        Assert.Equal(8, MatrixCoreMoeKernels.IntelSubGroupSize(new[] { 8, 16, 32 }));
        Assert.Equal(16, MatrixCoreMoeKernels.IntelSubGroupSize(new[] { 16, 32 }));
        Assert.Equal(0, MatrixCoreMoeKernels.IntelSubGroupSize(new[] { 32 }));
        Assert.Equal(0, MatrixCoreMoeKernels.IntelSubGroupSize(Array.Empty<int>()));
    }

    // ---- OpenCL: cl_intel_subgroup_matrix_multiply_accumulate ------------------------------------------------------

    private static OpenClBackend OpenClOrSkip()
    {
        Skip.IfNot(DirectOpenClContext.IsAvailable && DirectOpenClContext.GetDeviceCount() > 0, "No OpenCL device.");
        var backend = new OpenClBackend(deviceIndex: 0);
        if (!backend.IsAvailable)
        {
            // A device exists: a failed initialization is a regression to report, not a reason to skip.
            if (backend.InitializationState == GpuBackendInitializationState.Failed)
            {
                var failure = backend.InitializationException;
                backend.Dispose();
                throw new InvalidOperationException("OpenCL initialization failed.", failure);
            }
            backend.Dispose();
            Skip.If(true, "OpenCL backend did not initialize.");
        }
        return backend;
    }

    private static OpenClBackend IntelMatrixOrSkip()
    {
        var backend = OpenClOrSkip();
        if (backend.IntelMatrixSubGroupSize() == 0)
        {
            string name = backend.DeviceName;
            backend.Dispose();
            Skip.If(true, $"The OpenCL device '{name}' has no {MatrixCoreMoeKernels.IntelMatrixExtension} "
                + "(with cl_intel_required_subgroup_size, cl_khr_fp16 and sub-group size 8 or 16).");
        }
        return backend;
    }

    [SkippableTheory]
    [MemberData(nameof(MoeFusedPortTests.Shapes), MemberType = typeof(MoeFusedPortTests))]
    public void OpenCl_intel_matrix_core_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        using var backend = IntelMatrixOrSkip();
        using (Policy(matrixCores: true, reducedPrecision: true))
            CheckMatrixCore(backend, n, d, g, k, f, b, empty, Fp16Tolerance);
    }

    [SkippableFact]
    public void OpenCl_intel_matrix_core_non_finite_expert_weights_stay_in_their_expert()
    {
        using var backend = IntelMatrixOrSkip();
        using (Policy(matrixCores: true, reducedPrecision: true))
        {
            Assert.True(((IMoeKernelBackend)backend).MoeTensorCoreGemm, "the matrix-core GEMMs are not selected");
            MoeFusedPortTests.CheckNonFiniteExpert(backend, Fp16Tolerance);
        }
    }

    /// <summary>
    /// The Intel kernels with the extension's function replaced by an emulation written from its operand layout (lane i's
    /// a supplies A's k-columns 2i, 2i + 1 at sub-group size 8 or k-column i at 16; each lane's b its own column), so the
    /// tiling, staging, fp16 packing, expert walk and epilogue run on any OpenCL device with fp16, at both sub-group
    /// sizes, against the host reference and the non-finite-expert case.
    /// </summary>
    [SkippableTheory]
    [InlineData(8)]
    [InlineData(16)]
    public void OpenCl_intel_matrix_core_kernels_match_the_reference_over_an_emulated_mad(int subGroupSize)
    {
        using var backend = OpenClOrSkip();
        Skip.IfNot(backend.DeviceSupportsFp16, $"The OpenCL device '{backend.DeviceName}' has no cl_khr_fp16, which the emulation needs.");
        using (Policy(matrixCores: true, reducedPrecision: true))
        {
            Assert.True(backend.BuildMoeMatrixCoreKernels(subGroupSize, emulate: true), "the emulated matrix-core GEMMs did not build");
            Assert.Equal(subGroupSize, backend.MoeMatrixCoreSubGroupSize);
            foreach (var row in MoeFusedPortTests.Shapes)
                CheckMatrixCore(backend, (int)row[0], (int)row[1], (int)row[2], (int)row[3], (int)row[4], (int)row[5],
                    (int)row[6], Fp16Tolerance);
            MoeFusedPortTests.CheckNonFiniteExpert(backend, Fp16Tolerance);
        }
    }

    // The fp16 GEMMs are reduced precision: built or not, they run only when it is opted into.
    [SkippableFact]
    public void OpenCl_matrix_core_gemms_need_reduced_precision_opted_into()
    {
        using var backend = OpenClOrSkip();
        Skip.IfNot(backend.DeviceSupportsFp16, $"The OpenCL device '{backend.DeviceName}' has no cl_khr_fp16, which the emulation needs.");
        Assert.True(backend.BuildMoeMatrixCoreKernels(8, emulate: true), "the emulated matrix-core GEMMs did not build");
        using (Policy(matrixCores: true, reducedPrecision: false))
            Assert.False(((IMoeKernelBackend)backend).MoeTensorCoreGemm);
        using (Policy(matrixCores: false, reducedPrecision: true))
            Assert.False(((IMoeKernelBackend)backend).MoeTensorCoreGemm);
        using (Policy(matrixCores: true, reducedPrecision: true))
            Assert.True(((IMoeKernelBackend)backend).MoeTensorCoreGemm);
    }

    [SkippableFact]
    public void OpenCl_intel_matrix_module_builds_with_the_extension()
    {
        using var backend = IntelMatrixOrSkip();
        int sg = backend.IntelMatrixSubGroupSize();
        Assert.True(backend.BuildMoeMatrixCoreKernels(sg, emulate: false), "the matrix-core GEMMs did not build");
        Assert.Equal(sg, backend.MoeMatrixCoreSubGroupSize);
    }

    [Fact]
    public void Intel_module_declares_its_sub_group_size_and_every_kernel()
    {
        foreach (int sg in new[] { 8, 16 })
        {
            string source = MatrixCoreMoeKernels.GetIntelOpenClSource(sg);
            Assert.Contains("intel_reqd_sub_group_size(" + sg + ")", source);
            Assert.Contains("intel_sub_group_f16_f16_matrix_mad_k16", source);
            foreach (var name in MatrixCoreMoeKernels.GetIntelOpenClKernelNames())
                Assert.Contains("void " + name + "(", source);
            Assert.DoesNotContain("AIDN_MMA_EMULATE 1", source);
        }
        Assert.Throws<ArgumentOutOfRangeException>(() => MatrixCoreMoeKernels.GetIntelOpenClSource(32));
    }
}
