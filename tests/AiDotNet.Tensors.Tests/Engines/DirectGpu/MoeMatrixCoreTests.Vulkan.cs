using System;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

// VK_KHR_cooperative_matrix (GL_KHR_cooperative_matrix) MoE GEMMs.
public partial class MoeMatrixCoreTests
{
    // Shapes devices report (M, N, K, fp16 inputs, subgroup size): AMD RDNA3 (16x16x16 f16, wave32 and wave64), NVIDIA
    // (16x16x16 and 16x8x16 f16, 32), Intel Xe (8x16x16 f16 at 16 and 8x8x16 at 8), and fp32-input shapes (16x16x8,
    // 32x32x8 at 64) for the fp32 path; plus K = 32 for the deeper slab.
    public static readonly TheoryData<int, int, int, bool, int> CoopShapes = new()
    {
        { 16, 16, 16, true, 32 },
        { 16, 16, 16, true, 64 },
        { 16, 8, 16, true, 32 },
        { 8, 16, 16, true, 16 },
        { 8, 8, 16, true, 8 },
        { 16, 16, 32, true, 32 },
        { 16, 16, 8, false, 32 },
        { 32, 32, 8, false, 64 },
    };

    [SkippableTheory]
    [MemberData(nameof(CoopShapes))]
    public void Vulkan_cooperative_matrix_shaders_compile(int m, int n, int k, bool fp16, int subgroupSize)
    {
        using var compiler = new VulkanGlslCompiler(ShadercNativeBindings.shaderc_env_version_vulkan_1_1);
        Skip.IfNot(compiler.IsAvailable, "libshaderc (shaderc_shared) is not loadable next to the test binaries.");
        var shape = new MatrixCoreMoeKernels.CoopShape(m, n, k, fp16, subgroupSize);
        Assert.True(shape.Usable, shape.ToString());
        foreach (var (name, _, _) in MoeKernelTemplate.MatrixCoreGemms)
        {
            string source = MatrixCoreMoeKernels.GetVulkanSource(name, shape);
            Assert.True(compiler.CompileToSpirv(source) is not null, $"{name} at {shape}: {compiler.LastError}");
        }
    }

    [Fact]
    public void Vulkan_shape_selection_takes_a_usable_fp32_accumulating_subgroup_shape()
    {
        const int f16 = VulkanCooperativeMatrix.ComponentFloat16, f32 = VulkanCooperativeMatrix.ComponentFloat32;
        const int sub = VulkanCooperativeMatrix.ScopeSubgroup;
        var shapes = new[]
        {
            new VulkanCooperativeMatrixShape(16, 16, 16, f16, f16, f16, f16, false, sub),   // fp16 accumulator: no
            new VulkanCooperativeMatrixShape(16, 8, 16, f16, f16, f32, f32, false, sub),
            new VulkanCooperativeMatrixShape(16, 16, 16, f16, f16, f32, f32, false, sub),
            new VulkanCooperativeMatrixShape(16, 16, 16, f16, f16, f32, f32, false, 2),      // workgroup scope: no
            new VulkanCooperativeMatrixShape(64, 64, 16, f16, f16, f32, f32, false, sub),    // M > 32: no
        };
        var chosen = VulkanCooperativeMatrix.SelectShape(shapes, fp16Inputs: true, subgroupSize: 32, maxSharedBytes: 32768);
        Assert.True(chosen is { M: 16, N: 16, K: 16, Fp16Inputs: true, SubgroupSize: 32 }, chosen?.ToString() ?? "none");
        Assert.Null(VulkanCooperativeMatrix.SelectShape(shapes, fp16Inputs: false, subgroupSize: 32, maxSharedBytes: 32768));
        // The shared-memory limit: 20 KB of staging and result tile does not fit 16 KB.
        Assert.Null(VulkanCooperativeMatrix.SelectShape(shapes, fp16Inputs: true, subgroupSize: 32, maxSharedBytes: 16384));
    }

    private static VulkanBackend VulkanOrSkip()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        return backend;
    }

    private static MatrixCoreMoeKernels.CoopShape CoopOrSkip(VulkanBackend backend, bool fp16)
    {
        var device = VulkanDevice.Instance;
        Skip.IfNot(device.CooperativeMatrixEnabled,
            $"The Vulkan device '{device.DeviceName}' does not expose VK_KHR_cooperative_matrix (cooperativeMatrix feature, "
            + "with VK_EXT_subgroup_size_control computeFullSubgroups).");
        // Skip only when the device has no usable shape; a usable shape whose kernels did not build is a failure.
        var usable = fp16 && !device.ShaderFloat16Enabled
            ? null
            : VulkanCooperativeMatrix.SelectShape(device.CooperativeMatrixShapes, fp16, device.ComputeSubgroupSize,
                device.MaxSharedMemorySize);
        Skip.If(usable is null, $"The Vulkan device '{device.DeviceName}' reports no usable "
            + (fp16 ? "fp16" : "fp32") + "-input, fp32-accumulator subgroup cooperative-matrix shape (reported: "
            + string.Join("; ", device.CooperativeMatrixShapes) + $"; subgroup {device.ComputeSubgroupSize}).");
        var shape = backend.MoeCooperativeMatrixShape(fp16);
        Assert.True(shape is not null, $"The Vulkan device '{device.DeviceName}' has the usable shape {usable} but its "
            + "cooperative-matrix MoE GEMMs did not build: " + backend.MoeCooperativeMatrixBuildFailure(fp16));
        return shape ?? default;
    }

    [SkippableTheory]
    [MemberData(nameof(MoeFusedPortTests.Shapes), MemberType = typeof(MoeFusedPortTests))]
    public void Vulkan_cooperative_matrix_fp16_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        var backend = VulkanOrSkip();
        using (Policy(matrixCores: true, reducedPrecision: true))
        {
            CoopOrSkip(backend, fp16: true);
            Assert.Equal(MatrixCorePrecision.Fp16, backend.MoeMatrixCorePrecision);
            CheckMatrixCore(backend, n, d, g, k, f, b, empty, Fp16Tolerance);
        }
    }

    [SkippableTheory]
    [MemberData(nameof(MoeFusedPortTests.Shapes), MemberType = typeof(MoeFusedPortTests))]
    public void Vulkan_cooperative_matrix_fp32_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        var backend = VulkanOrSkip();
        using (Policy(matrixCores: true, reducedPrecision: false))
        {
            CoopOrSkip(backend, fp16: false);
            Assert.Equal(MatrixCorePrecision.Fp32, backend.MoeMatrixCorePrecision);
            CheckMatrixCore(backend, n, d, g, k, f, b, empty, Fp32Tolerance);
        }
    }

    [SkippableFact]
    public void Vulkan_cooperative_matrix_non_finite_expert_weights_stay_in_their_expert()
    {
        var backend = VulkanOrSkip();
        var device = VulkanDevice.Instance;
        Skip.IfNot(device.CooperativeMatrixEnabled,
            $"The Vulkan device '{device.DeviceName}' does not expose VK_KHR_cooperative_matrix (cooperativeMatrix feature).");
        bool any = false;
        foreach (bool fp16 in new[] { false, true })
        {
            if (backend.MoeCooperativeMatrixShape(fp16) is null) continue;
            any = true;
            using (Policy(matrixCores: true, reducedPrecision: fp16))
            {
                Assert.Equal(fp16 ? MatrixCorePrecision.Fp16 : MatrixCorePrecision.Fp32, backend.MoeMatrixCorePrecision);
                MoeFusedPortTests.CheckNonFiniteExpert(backend, fp16 ? Fp16Tolerance : Fp32Tolerance);
            }
        }
        Skip.IfNot(any, $"The Vulkan device '{device.DeviceName}' reports no usable cooperative-matrix shape.");
    }

    // Without the extension the backend reports no matrix-core GEMMs whatever the policy, and the FMA kernels run.
    [SkippableFact]
    public void Vulkan_without_cooperative_matrices_keeps_the_fma_kernels()
    {
        var backend = VulkanOrSkip();
        var device = VulkanDevice.Instance;
        Skip.If(device.CooperativeMatrixEnabled, $"The Vulkan device '{device.DeviceName}' has cooperative matrices.");
        using (Policy(matrixCores: true, reducedPrecision: true))
        {
            var moe = (IMoeKernelBackend)backend;
            Assert.False(moe.MoeTensorCoreGemm);
            var recording = new MoeFusedPortTests.RecordingMoeBackend(moe);
            MoeFusedPortTests.Check(backend, 37, 20, 7, 3, 13, 1, 2, recording);
            Assert.Contains(MoeKernelTemplate.Up, recording.Launched);
            Assert.DoesNotContain(MoeKernelTemplate.Up + MoeKernelTemplate.TensorCoreSuffix, recording.Launched);
        }
    }
}
