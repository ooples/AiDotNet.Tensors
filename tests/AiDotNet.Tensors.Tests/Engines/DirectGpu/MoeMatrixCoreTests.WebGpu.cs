#if NET7_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

// WebGPU subgroup-matrix MoE GEMMs (Dawn's chromium-experimental-subgroup-matrix). The WGSL is compiled with Tint
// (AIDOTNET_TINT: a tint executable from a Dawn release); the parity tests need a Dawn adapter (AIDOTNET_WEBGPU_NODE_DIR)
// that exposes the feature.
public partial class MoeMatrixCoreTests
{
    public static TheoryData<int, int, int, bool, int, bool> SubgroupMatrixShapes()
    {
        var data = new TheoryData<int, int, int, bool, int, bool>();
        foreach (bool legacy in new[] { false, true })
        {
            data.Add(8, 8, 8, false, 32, legacy);      // Apple / Metal f32
            data.Add(8, 8, 8, true, 32, legacy);       // Apple / Metal f16
            data.Add(16, 16, 16, true, 64, legacy);    // AMD wave64
            data.Add(16, 16, 16, false, 32, legacy);
            data.Add(16, 8, 16, true, 32, legacy);     // NVIDIA
            data.Add(8, 16, 16, true, 16, legacy);     // Intel
            data.Add(16, 16, 32, true, 32, legacy);
        }
        return data;
    }

    [SkippableTheory]
    [MemberData(nameof(SubgroupMatrixShapes))]
    public void WebGpu_subgroup_matrix_shaders_compile(int m, int n, int k, bool fp16, int maxSubgroup, bool legacy)
    {
        string? tint = Environment.GetEnvironmentVariable("AIDOTNET_TINT");
        Skip.If(string.IsNullOrEmpty(tint) || !File.Exists(tint),
            "Set AIDOTNET_TINT to a tint executable (a Dawn release's bin/tint) to compile the WGSL.");
        var shape = new WebGpuSubgroupMatrixShape(m, n, k, fp16, maxSubgroup);
        Assert.True(shape.Usable);
        string dir = Path.Combine(Path.GetTempPath(), "aidotnet-tint-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            foreach (var (name, _, _) in MoeKernelTemplate.MatrixCoreGemms)
            {
                string entry = MatrixCoreMoeKernels.KernelName(name, fp16 ? MatrixCorePrecision.Fp16 : MatrixCorePrecision.Fp32);
                string file = Path.Combine(dir, entry + ".wgsl");
                File.WriteAllText(file, WebGpuMatrixCoreMoeKernels.Source(name, shape, entry, legacy));
                var psi = new ProcessStartInfo(tint ?? "")
                {
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                };
                foreach (var arg in new[] { "--format", "spvasm", file, "-o", Path.Combine(dir, entry + ".spvasm") })
                    psi.ArgumentList.Add(arg);
                using var process = Process.Start(psi) ?? throw new InvalidOperationException("tint did not start.");
                // Both streams read asynchronously before the bounded wait, so a stalled tint reaches the timeout.
                var stdout = process.StandardOutput.ReadToEndAsync();
                var stderr = process.StandardError.ReadToEndAsync();
                if (!process.WaitForExit(60000))
                {
                    try { process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
                    Assert.Fail($"tint timed out on {entry}.");
                }
                process.WaitForExit();
                string output = stdout.Result + stderr.Result;
                Assert.True(process.ExitCode == 0 && !output.Contains("error", StringComparison.OrdinalIgnoreCase),
                    $"{entry} at {shape} ({(legacy ? "col_major bool" : "majorness")} spelling) does not compile:\n{output}");
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static readonly List<(string, string, int, int, int)> DawnD3D12Configs = new()
    {
        ("f16", "f16", 16, 16, 16), ("f16", "f32", 16, 16, 16), ("f32", "f32", 8, 8, 8), ("f16", "f32", 8, 8, 8),
    };

    [Fact]
    public void Subgroup_matrix_shape_selection_prefers_16x16x16_with_an_f32_result()
    {
        var f16 = WebGpuBackend.SelectSubgroupMatrixShape(DawnD3D12Configs, fp16Inputs: true, shaderF16: true, maxSubgroupSize: 64);
        Assert.NotNull(f16);
        Assert.Equal((16, 16, 16, true, 64), (f16.Value.M, f16.Value.N, f16.Value.K, f16.Value.Fp16Inputs, f16.Value.MaxSubgroupSize));
        var f32 = WebGpuBackend.SelectSubgroupMatrixShape(DawnD3D12Configs, fp16Inputs: false, shaderF16: true, maxSubgroupSize: 32);
        Assert.NotNull(f32);
        Assert.Equal((8, 8, 8, false), (f32.Value.M, f32.Value.N, f32.Value.K, f32.Value.Fp16Inputs));
        // f16 components without shader-f16, f16 results, and unknown subgroup sizes.
        Assert.Null(WebGpuBackend.SelectSubgroupMatrixShape(DawnD3D12Configs, fp16Inputs: true, shaderF16: false, maxSubgroupSize: 32));
        Assert.Null(WebGpuBackend.SelectSubgroupMatrixShape(new[] { ("f16", "f16", 16, 16, 16) }, true, true, 32));
        Assert.Equal(128, WebGpuBackend.SelectSubgroupMatrixShape(DawnD3D12Configs, false, false, 0)?.MaxSubgroupSize);
        // Shapes the 64 x 64 tile cannot split, or whose staging exceeds 16 KB of workgroup storage.
        Assert.Null(WebGpuBackend.SelectSubgroupMatrixShape(new[] { ("f32", "f32", 64, 8, 8) }, false, false, 32));
        Assert.Null(WebGpuBackend.SelectSubgroupMatrixShape(new[] { ("f32", "f32", 16, 16, 32) }, false, false, 32));
        Assert.Null(WebGpuBackend.SelectSubgroupMatrixShape(new[] { ("f32", "f32", 8, 8, 8) }, false, false, 48));
    }

    private static WebGpuSubgroupMatrixShape SubgroupMatrixOrSkip(WebGpuBackend backend, bool fp16)
    {
        var (maxSubgroup, shaderF16, configs) = WebGpuBackend.SubgroupMatrixConfigs();
        Skip.If(configs.Count == 0, "The Dawn adapter does not expose chromium-experimental-subgroup-matrix.");
        var wanted = WebGpuBackend.SelectSubgroupMatrixShape(configs, fp16, shaderF16, maxSubgroup);
        Skip.If(wanted is null, "The Dawn adapter reports no usable " + (fp16 ? "f16" : "f32")
            + "-component, f32-result subgroup-matrix configuration (reported: "
            + string.Join("; ", configs) + $"; shader-f16 {shaderF16}; subgroups up to {maxSubgroup}).");
        // A configuration the adapter reports must build: a failure here is a generator bug, not a missing capability.
        var built = backend.MoeSubgroupMatrixShape(fp16);
        Assert.True(built is not null, $"The subgroup-matrix MoE GEMMs at {wanted} did not build.");
        return built ?? default;
    }

    [SkippableTheory]
    [MemberData(nameof(MoeFusedPortTests.Shapes), MemberType = typeof(MoeFusedPortTests))]
    public void WebGpu_subgroup_matrix_fp32_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        using (Policy(matrixCores: true, reducedPrecision: false))
        {
            SubgroupMatrixOrSkip(backend, fp16: false);
            Assert.Equal(MatrixCorePrecision.Fp32, backend.MoeMatrixCorePrecision);
            CheckMatrixCore(backend, n, d, g, k, f, b, empty, Fp32Tolerance);
        }
    }

    [SkippableTheory]
    [MemberData(nameof(MoeFusedPortTests.Shapes), MemberType = typeof(MoeFusedPortTests))]
    public void WebGpu_subgroup_matrix_fp16_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        using (Policy(matrixCores: true, reducedPrecision: true))
        {
            SubgroupMatrixOrSkip(backend, fp16: true);
            Assert.Equal(MatrixCorePrecision.Fp16, backend.MoeMatrixCorePrecision);
            CheckMatrixCore(backend, n, d, g, k, f, b, empty, Fp16Tolerance);
        }
    }

    [SkippableFact]
    public void WebGpu_subgroup_matrix_non_finite_expert_weights_stay_in_their_expert()
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        var (maxSubgroup, shaderF16, configs) = WebGpuBackend.SubgroupMatrixConfigs();
        Skip.If(configs.Count == 0, "The Dawn adapter does not expose chromium-experimental-subgroup-matrix.");
        bool any = false;
        foreach (bool fp16 in new[] { false, true })
        {
            if (WebGpuBackend.SelectSubgroupMatrixShape(configs, fp16, shaderF16, maxSubgroup) is null) continue;
            any = true;
            SubgroupMatrixOrSkip(backend, fp16);
            using (Policy(matrixCores: true, reducedPrecision: fp16))
            {
                Assert.Equal(fp16 ? MatrixCorePrecision.Fp16 : MatrixCorePrecision.Fp32, backend.MoeMatrixCorePrecision);
                MoeFusedPortTests.CheckNonFiniteExpert(backend, fp16 ? Fp16Tolerance : Fp32Tolerance);
            }
        }
        Skip.IfNot(any, "The Dawn adapter reports no usable subgroup-matrix configuration (reported: "
            + string.Join("; ", configs) + ").");
    }

    // Without the feature the backend reports no matrix-core GEMMs whatever the policy, and the FMA kernels run.
    [SkippableFact]
    public void WebGpu_without_subgroup_matrices_keeps_the_fma_kernels()
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        var (_, _, configs) = WebGpuBackend.SubgroupMatrixConfigs();
        Skip.If(configs.Count > 0, "The Dawn adapter exposes chromium-experimental-subgroup-matrix.");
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
#endif
